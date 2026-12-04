"""Archive completed Work1 and historical five-objective comparisons."""

from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent / "fuxian/DPR/runs/experiments"
WORK1 = EXPERIMENTS / "sa5_work1_cai2026_full45_20seed_multi_m_20261126"
VND = EXPERIMENTS / "v5_vnd_randomq45_20seed_20261102"
ABLATION = EXPERIMENTS / "sa5_cai2026_core_mechanism_ablations_20261110"
TARGET = ROOT / "experiments"
WORK1_TARGET = Path("solver-comparisons/work1-m2-m5-45iid-20seed")
R2_TARGET = Path("solver-comparisons/r2-m5-45iid-20seed")
ABLATION_TARGET = Path("ablations/v12-m5-45iid-3seed")


def read(path):
    return json.loads(path.read_bytes())


def copy(source, destination):
    target = TARGET / destination
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def copy_tree(source, destination, types):
    for path in source.rglob("*"):
        if path.is_file() and path.suffix in types and "__pycache__" not in path.parts:
            copy(path, destination / path.relative_to(source))


def pack(destination, entries, source, *, require_physical=False):
    target = TARGET / destination
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with gzip.open(target, "wt", encoding="utf-8", compresslevel=3) as stream:
        for path, iid, seed, method, objectives, budget in entries:
            raw = path.read_bytes()
            result = json.loads(raw)
            if (result["iid"], result["seed"], result["method"], result["budget_seconds"]) != (iid, seed, method, budget):
                raise ValueError(f"Unexpected result identity: {path}")
            if objectives is not None and (
                tuple(result["active_objectives"]) != objectives or result["physical_audit_passed"] is not True
            ):
                raise ValueError(f"Unexpected objectives or physical audit: {path}")
            if require_physical and result["physical_audit_passed"] is not True:
                raise ValueError(f"Physical audit failed: {path}")
            if not result["archive"] or any(len(point["objectives"]) != 5 for point in result["archive"]):
                raise ValueError(f"Invalid five-objective archive: {path}")
            result.pop("worker_identity", None)
            record = dict(source=path.relative_to(source).as_posix(),
                          source_sha256=hashlib.sha256(raw).hexdigest(), result=result)
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    if target.stat().st_size >= 100 * 1024 * 1024:
        raise ValueError(f"Result shard exceeds the GitHub file limit: {target}")
    return count


def archive_work1():
    settings = runpy.run_path(str(WORK1 / "repo/settings.py"))
    goals, iids, seeds, methods, budgets = (
        settings[key] for key in ("GOALS", "TEST_IDS", "TEST_SEEDS", "ALL_METHODS", "BUDGETS")
    )
    receipt = read(WORK1 / "COMPLETE.json")
    if receipt["passed"] is not True or receipt["total_runs"] != 21600:
        raise ValueError("Work1 campaign is incomplete")
    for name, version_key, weight in (
        ("work1", "OURS_SHA256", "cycle_8.pt"),
        ("baselines", "DR_ALNS_SHA256", "cycle_12.pt"),
    ):
        path = ROOT / "versions/work1_multi_m_frozen_20261121/checkpoints" / name / weight
        if hashlib.sha256(path.read_bytes()).hexdigest() != settings[version_key]:
            raise ValueError(f"Checkpoint mismatch: {path}")
    jobs = []
    for m in goals:
        analysis = WORK1 / f"analysis/by_m/M{m}"
        audit = read(analysis / "AUDIT.json")
        if audit["passed"] is not True or not audit["physical_audit"] or audit["runs"] != 5400:
            raise ValueError(f"Work1 audit failed for M={m}")
        with (analysis / "per_run.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        actual = {(row["iid"], int(row["seed"]), row["method"]) for row in rows}
        if len(rows) != 5400 or actual != set(itertools.product(iids, seeds, methods)):
            raise ValueError(f"Work1 score coverage mismatch for M={m}")
        for iid in iids:
            entries = [
                (WORK1 / f"runs/m{m}/{iid}/seed_{seed}/results/{method}.json",
                 iid, seed, method, goals[m], budgets[iid])
                for seed, method in itertools.product(seeds, methods)
            ]
            jobs.append((WORK1_TARGET / f"m{m}/results/{iid}.jsonl.gz", entries, WORK1))
        copy_tree(analysis, WORK1_TARGET / f"m{m}/analysis", {".csv", ".json", ".md"})
    copy_tree(WORK1 / "repo", WORK1_TARGET / "source/repo", {".py", ".md", ".json"})
    copy(WORK1 / "analysis/CROSS_M_SUMMARY.md", WORK1_TARGET / "REPORT.md")
    for name in ("PROTOCOL.md", "COMPLETE.json", "SMOKE_CALIBRATION.json"):
        copy(WORK1 / name, WORK1_TARGET / "evidence" / name)
    with ThreadPoolExecutor(max_workers=3) as pool:
        counts = []
        for i, count in enumerate(pool.map(lambda job: pack(*job), jobs), 1):
            counts.append(count)
            if i % len(iids) == 0:
                print(f"Work1: {sum(counts)}/21600", flush=True)
    return sum(counts)


def archive_r2():
    analysis = VND / "analysis/vnd"
    if read(analysis / "AUDIT.json")["passed"] is not True:
        raise ValueError("Historical VND report audit failed")
    with (analysis / "per_run_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    vnd = [row for row in rows if row["method"] == "vnd"]
    iids = sorted({row["iid"] for row in vnd}, key=lambda s: tuple(map(int, s.split("-"))))
    seeds = range(20261024, 20261044)
    keys = {(row["iid"], int(row["seed"])) for row in vnd}
    if len(rows) != 3600 or len(vnd) != 900 or len(iids) != 45 or keys != set(itertools.product(iids, seeds)):
        raise ValueError("Historical VND coverage mismatch")
    budgets = read(VND / "eval_config.json")["solve_seconds_by_instance"]
    count = 0
    for iid in iids:
        entries = [
            (VND / f"evaluation/vnd/compact/{iid}_seed{seed}_vnd.json", iid, seed, "vnd", None, budgets[iid])
            for seed in seeds
        ]
        count += pack(R2_TARGET / f"results/vnd/{iid}.jsonl.gz", entries, VND)
    copy_tree(analysis, R2_TARGET / "analysis", {".csv", ".json", ".md"})
    paper = ROOT.parent / "outputs/vnd_final_45iid20seed_paper_20261103"
    copy_tree(paper, R2_TARGET / "paper_summary", {".csv", ".json", ".md", ".py"})
    copy_tree(VND / "repo", R2_TARGET / "source/repo", {".py", ".md", ".json"})
    for name in ("coordinator.py", "coordinator_resume.py", "coordinator_report_resume.py", "baseline_search.py",
                 "baseline_summary.py", "search_variants.py", "run_variant.py", "bench.py", "campaign_common.py",
                 "audit_seed.py", "analyze_completed.py", "prepare_references.py"):
        copy(VND / name, R2_TARGET / "source" / name)
    for name in ("PROTOCOL.md", "plan.json", "eval_config.json", "boxes.json"):
        copy(VND / name, R2_TARGET / "evidence" / name)
    copy(VND / "evaluation/vnd/COMPLETE.json", R2_TARGET / "evidence/VND_COMPLETE.json")
    return count


def archive_ablation():
    audit = read(ABLATION / "analysis/AUDIT.json")
    if audit["passed"] is not True or audit["runs"] != 540:
        raise ValueError("V12 ablation audit failed")
    rows = read(ABLATION / "completed.json")
    methods = ("ours_v12", "ablation_no_adaptive_q", "ablation_no_coupled_repair", "ablation_no_multimode")
    iids = sorted({row["iid"] for row in rows})
    seeds = range(20261104, 20261107)
    keys = {(row["iid"], row["seed"], row["method"]): Path(row["path"]) for row in rows}
    if len(iids) != 45 or len(rows) != 540 or set(keys) != set(itertools.product(iids, seeds, methods)):
        raise ValueError("V12 ablation coverage mismatch")
    budgets = runpy.run_path(str(WORK1 / "repo/settings.py"))["BUDGETS"]
    prefix = ABLATION_TARGET
    for path in (ABLATION / "formal").glob("*/*/initial_reference.json"):
        copy(path, prefix / "initial_references" / path.relative_to(ABLATION / "formal"))
    copy_tree(ABLATION / "analysis", prefix / "analysis", {".md", ".csv", ".json"})
    copy_tree(ABLATION / "repo", prefix / "source/repo", {".py", ".md", ".json"})
    for name in ("coordinator.py", "PROTOCOL.md", "SMOKE.json"):
        copy(ABLATION / name, prefix / name)
    jobs = []
    for iid in iids:
        entries = [(keys[iid, seed, method], iid, seed, method, None, budgets[iid])
                   for seed, method in itertools.product(seeds, methods)]
        jobs.append((prefix / "results" / f"{iid}.jsonl.gz", entries))
    with ThreadPoolExecutor(max_workers=3) as pool:
        return sum(pool.map(lambda job: pack(*job, EXPERIMENTS, require_physical=True), jobs))


def write_verification(counts):
    (TARGET / "VERIFICATION.json").write_text(json.dumps({
        "archived_runs": counts,
        "work1_report_rows_verified": 21600,
        "historical_four_method_report_rows": 3600,
        "source_search_runs_started": 0,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    TARGET.mkdir(exist_ok=True)
    counts = dict(r2_vnd=archive_r2(), work1_full45=archive_work1())
    for name, folder in (
        ("offline_cai2026_vs_lb_45iid_merged_audit", "v12-vs-lb"),
        ("offline_work1_cycle8_vs_dbmt_45iid_mean_hv", "work1-vs-dbmt"),
        ("offline_work1_cycle8_vs_hemt_45iid_hv_igd_wilcoxon", "work1-vs-hemt"),
    ):
        copy_tree(EXPERIMENTS / name, Path("offline-comparisons") / folder, {".csv", ".md", ".py"})
    counts["v12_ablation"] = archive_ablation()
    write_verification(counts)
    print(counts, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--append-ablation"]:
        counts = read(TARGET / "VERIFICATION.json")["archived_runs"]
        counts["v12_ablation"] = archive_ablation()
        write_verification(counts)
        print(counts, flush=True)
    else:
        main()
