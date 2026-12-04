"""Compare archived five-objective fronts without loading or running any solver."""

from collections import defaultdict
import csv
from importlib.metadata import version
import json
from pathlib import Path
import re

import moocore
import numpy as np


OUTPUT = Path(__file__).resolve().parent
WORKSPACE = Path("D:/WorkSpace")
EXPERIMENT = WORKSPACE / "fuxian/DPR/runs/experiments/sa5_cai2026_full45_20seed_v12_alns_vnd_20261108"
BOXES = WORKSPACE / "destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102/evaluation_source/boxes.json"
LB = WORKSPACE / "毕业文件整理-梁飚/毕业文件整理-梁飚/工作一"
MAPPING = LB / "实验代码/Mytxt.txt"
BASELINES = LB / "实验数据/算法性能验证"
LB_DIRS = {
    "dbmt": "DBMT实验结果",
    "alsc_mma": "ALSC-MMA实验结果",
    "hemt": "HEMT实验结果",
    "mdls": "MDLS实验结果",
}
LOCAL_METHODS = ("ours_v12", "alns", "vnd")
METHODS = ("ours_v12", *LB_DIRS, "alns", "vnd")
SCOPES = ("all", "50", "150", "250")
SEEDS = range(20261104, 20261124)
OBJECTIVES = ("vehicles", "distance", "makespan", "waiting", "delay")
METRICS = ("merged_hv", "merged_igd_plus")
TOL = 1e-12


def read_json(path):
    return json.loads(path.read_bytes())


def read_mapping():
    tasks = {}
    lines = MAPPING.read_text(encoding="utf-8-sig").splitlines()
    expected = [f"{n}-{d}-{tw}" for n in (50, 150, 250) for d in range(3) for tw in range(5)]
    if len(lines) < 45:
        raise ValueError(f"Expected at least 45 lines in {MAPPING}")
    for task, line in enumerate(lines[:45], 1):
        n, stop_time, *files = line.split()
        n = int(n)
        descriptors = [re.search(r"test(\d+)-[^.]+\.d(\d+)\.tw(\d+)", name) for name in files]
        if len(descriptors) != 3 or any(match is None for match in descriptors):
            raise ValueError(f"Invalid instance files on line {task} of {MAPPING}")
        ids = {"-".join(match.groups()) for match in descriptors}
        if ids != {expected[task - 1]} or n != int(expected[task - 1].split("-")[0]):
            raise ValueError(f"Task {task} maps to {ids}, expected {expected[task - 1]}")
        tasks[expected[task - 1]] = (task, n, float(stop_time))
    return tasks


def read_index(tasks):
    paths = {}
    for row in read_json(EXPERIMENT / "completed.json"):
        key = row["iid"], row["method"], row["seed"]
        path = Path(row["path"])
        if key in paths or not path.is_absolute():
            raise ValueError(f"Invalid or duplicate completed entry {key} in {path}")
        paths[key] = path
    expected = {(iid, method, seed) for iid in tasks for method in LOCAL_METHODS for seed in SEEDS}
    if paths.keys() != expected or len(set(paths.values())) != len(paths):
        raise ValueError(f"Invalid completed index: missing={expected - paths.keys()}, extra={paths.keys() - expected}")
    return paths


def checked_points(values, path):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 5 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"Expected a nonempty finite five-objective archive in {path}")
    return array


def read_local(path, iid, method, seed, budget):
    result = read_json(path)
    identity = result["iid"], result["method"], result["seed"], result["budget_seconds"]
    if identity != (iid, method, seed, budget) or result.get("physical_audit_passed") is not True:
        raise ValueError(f"Result metadata or physical audit mismatch in {path}: {identity}")
    return checked_points([point["objectives"] for point in result["archive"]], path)


def read_baseline(path):
    values = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            columns = line.split()
            if columns:
                values.append([float(value) for value in columns[:5]])
    return checked_points(values, path)


def nondominated(arrays):
    unique = np.unique(np.concatenate(arrays, axis=0), axis=0)
    return unique[moocore.is_nondominated(unique)]


def score_instance(iid, task, n, local_time, lb_time, scale, fronts, raw_counts, methods):
    reference = nondominated([fronts[method] for method in methods])
    ideal = reference.min(axis=0)
    span = reference.max(axis=0) - ideal
    zero = span / scale <= TOL
    divisor = np.where(zero, 1.0, span)

    def normalize(points):
        return np.where(zero, 0.0, (points - ideal) / divisor)

    normalized_reference = normalize(reference)
    rows = []
    for method in methods:
        normalized = normalize(fronts[method])
        hv = float(moocore.hypervolume(normalized, ref=[1.1] * 5))
        igd = float(moocore.igd_plus(normalized, ref=normalized_reference))
        if not (np.isfinite(hv) and np.isfinite(igd) and hv >= 0 and igd >= 0):
            raise ValueError(f"Invalid indicator for {iid}, {method}: {hv}, {igd}")
        rows.append(dict(
            iid=iid, n=n, task=task, method=method, runs=20,
            indexed_v12_budget_s=local_time, lb_mytxt_stop_time_s=lb_time,
            merged_hv=hv, merged_igd_plus=igd, input_points=raw_counts[method],
            merged_front_size=len(fronts[method]), reference_front_size=len(reference),
            zero_span_objectives=",".join(name for name, is_zero in zip(OBJECTIVES, zero) if is_zero),
            ideal=json.dumps(ideal.tolist()), span=json.dumps(span.tolist()),
        ))
    return rows


def exact_signedrank(differences):
    """Enumerate the sign-assignment rank-sum distribution by dynamic programming."""
    nonzero = differences[np.abs(differences) > TOL]
    if not len(nonzero):
        return 1.0
    magnitude = np.abs(nonzero)
    order = np.argsort(magnitude)
    doubled = np.empty(len(nonzero), dtype=int)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and magnitude[order[end]] == magnitude[order[start]]:
            end += 1
        doubled[order[start:end]] = start + end + 1
        start = end
    total = int(doubled.sum())
    observed = int(doubled[nonzero > 0].sum())
    counts = [1] + [0] * total
    maximum = 0
    for rank in map(int, doubled):
        for subtotal in range(maximum, -1, -1):
            counts[subtotal + rank] += counts[subtotal]
        maximum += rank
    tail = min(observed, total - observed)
    return min(1.0, 2 * sum(counts[:tail + 1]) / (2 ** len(nonzero)))


def summarize(rows, methods):
    macro, tests = [], []
    for scope in SCOPES:
        selected = [row for row in rows if scope == "all" or str(row["n"]) == scope]
        by_method = defaultdict(dict)
        for row in selected:
            by_method[row["method"]][row["iid"]] = row
        iids = tuple(by_method["ours_v12"])
        family = []
        for method in methods:
            macro.append(dict(scope=scope, method=method, instances=len(iids), **{
                metric: float(np.mean([by_method[method][iid][metric] for iid in iids]))
                for metric in METRICS
            }))
            if method == "ours_v12":
                continue
            for metric, sign in zip(METRICS, (1, -1)):
                diff = np.array([sign * (by_method["ours_v12"][iid][metric] - by_method[method][iid][metric])
                                 for iid in iids])
                wins = int(np.count_nonzero(diff > TOL))
                losses = int(np.count_nonzero(diff < -TOL))
                family.append(dict(scope=scope, baseline=method, metric=metric, pairs=len(diff),
                                   wins=wins, ties=len(diff) - wins - losses, losses=losses,
                                   mean_advantage=float(diff.mean()), raw_p=exact_signedrank(diff)))
        previous = 0.0
        for index, row in enumerate(sorted(family, key=lambda item: item["raw_p"])):
            previous = min(1.0, max(previous, (len(family) - index) * row["raw_p"]))
            row["holm_p"] = previous
        for row in family:
            row["holm_family_size"] = len(family)
        tests.extend(family)
    return macro, tests


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, group, macro, tests, rows, mismatches):
    timed = group == "six_way_timed"
    lines = [
        f"# MOVRPTW 五目标合并档案对照 · {group}", "",
        "45 个实例，按 n=50、150、250 分为三组，每组 15 例。"
        "每个方法在每例上合并 20 次运行，本方使用种子 20261104–20261123，"
        "梁飚归档使用 task 1–45 对应的 result 0–19。", "",
        ("六方法为按限时协议归类的历史结果。"
         if timed else "七方法包含 DBMT。其 main.cpp 读入 stopTime，但 200 代循环没有按该值截止。"),
        "梁飚的 ALSC-MMA、HEMT、MDLS 依照提供的限时口径归类。"
        "归档目标向量只提供最终结果，本次可核查的是名义预算与本方归档元数据。", "",
    ]
    if mismatches:
        values = "、".join(f"{iid}（本方 {local:g} 秒，梁飚 Mytxt.txt {external:g} 秒）"
                          for iid, local, external in mismatches)
        lines.extend([f"预算核对发现 {values}。全 45 例均按原归档纳入，"
                      "该实例的名义预算存在差异。", ""])
    lines.extend([
        f"五目标依次为车辆数、总距离、完工时间、等待、延迟，均最小化。"
        f"用 moocore {version('moocore')} 对各方法 20 次档案去重并筛非支配点，"
        "然后在本组内部逐例构造共同经验前沿。由该前沿估计 ideal 和 span，"
        "当 span / 物理尺度 ≤ 1e-12 时统一置零。归一化的 HV 参考点五维均为 1.1，"
        "IGD+ 使用归一化的共同经验前沿。两组各有自己的参考集。", "",
        "## IID 等权宏平均", "",
        "| 范围 | 方法 | 实例数 | 合并 HV ↑ | 合并 IGD+ ↓ |",
        "|---|---|---:|---:|---:|",
    ])
    for row in macro:
        lines.append(f"| {row['scope']} | {row['method']} | {row['instances']} | "
                     f"{row['merged_hv']:.9f} | {row['merged_igd_plus']:.9f} |")
    lines.extend([
        "", "## Ours 对基线的配对检验", "",
        "以 IID 为配对单位，胜负按指标改进方向判断。绝对差 ≤ 1e-12 视为平局并从秩统计中剔除，"
        "相同绝对差使用平均秩。双侧 p 值来自条件精确符号翻转分布。"
        f"每个范围内对所有基线 × 两指标做 Holm 校正（每族 {tests[0]['holm_family_size']} 项）。", "",
        "| 范围 | 基线 | 指标 | IID 对数 | 胜/平/负 | raw_p | holm_p |",
        "|---|---|---|---:|---|---:|---:|",
    ])
    for row in tests:
        lines.append(f"| {row['scope']} | {row['baseline']} | {row['metric']} | {row['pairs']} | "
                     f"{row['wins']}/{row['ties']}/{row['losses']} | {row['raw_p']:.9g} | {row['holm_p']:.9g} |")
    zeros = {row["iid"]: row["zero_span_objectives"] for row in rows if row["zero_span_objectives"]}
    lines.extend(["", f"{len(zeros)} 个实例存在零跨度坐标。逐例前沿大小、ideal、span、"
                  "置零目标和预算见 [per_instance.csv](per_instance.csv)。", "",
                  "[宏平均 CSV](macro.csv) · [配对检验 CSV](tests.csv)", "",
                  f"数据来源见 [脚本](../audit_merged.py) 中的 completed.json、boxes.json、Mytxt.txt 和四个归档目录。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    tasks = read_mapping()
    index = read_index(tasks)
    budgets = read_json(EXPERIMENT / "plan.json")["budgets"]
    boxes = read_json(BOXES)
    groups = {"seven_way": METHODS, "six_way_timed": tuple(method for method in METHODS if method != "dbmt")}
    tables = {group: [] for group in groups}
    mismatches = [(iid, budgets[iid], stop) for iid, (_, _, stop) in tasks.items() if budgets[iid] != stop]
    for iid, (task, n, stop_time) in tasks.items():
        scale = np.asarray(boxes[iid]["scale"], dtype=float)
        if scale.shape != (5,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError(f"Invalid five-objective scale for {iid}")
        fronts, raw_counts = {}, {}
        for method in METHODS:
            if method in LB_DIRS:
                folder = BASELINES / LB_DIRS[method]
                archives = [read_baseline(folder / f"task {task} result {run}.txt") for run in range(20)]
            else:
                archives = [read_local(index[iid, method, seed], iid, method, seed, budgets[iid]) for seed in SEEDS]
            fronts[method] = nondominated(archives)
            raw_counts[method] = sum(map(len, archives))
        for group, methods in groups.items():
            tables[group].extend(score_instance(iid, task, n, budgets[iid], stop_time, scale, fronts, raw_counts, methods))
        print(f"{task:02d}/45 {iid}", flush=True)
    for group, methods in groups.items():
        rows = tables[group]
        macro, tests = summarize(rows, methods)
        folder = OUTPUT / group
        folder.mkdir(exist_ok=True)
        write_csv(folder / "per_instance.csv", rows)
        write_csv(folder / "macro.csv", macro)
        write_csv(folder / "tests.csv", tests)
        write_report(folder / "REPORT.md", group, macro, tests, rows, mismatches)


if __name__ == "__main__":
    main()
