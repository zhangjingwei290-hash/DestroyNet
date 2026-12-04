"""Metrics in the selected M-dimensional space with paired IID comparisons."""
from collections import defaultdict
from itertools import combinations
from statistics import stdev
import numpy as np
import moocore

from settings import ALL_METHODS, GOALS
from statistics_base import dump, holm, signedrank, table


def points(result):
    return np.asarray([p['objectives'] for p in result['archive']])[:, result['active_objectives']]


def common_reference(arrays, scale):
    data = np.unique(np.concatenate(arrays), axis=0)
    front = data[moocore.is_nondominated(data)]
    ideal = front.min(0)
    span = front.max(0) - ideal
    return front, ideal, span, span / scale <= 1e-12


def metrics(values, ref):
    front, ideal, span, zero = ref
    def normalize(x):
        return np.where(zero, 0.0, (x - ideal) / np.where(zero, 1.0, span))
    x = normalize(values)
    return dict(
        hv=float(moocore.hypervolume(x, ref=[1.1] * len(ideal))),
        igd_plus=float(moocore.igd_plus(x, ref=normalize(front))),
    )


def report_dimension(results, out, m, methods=None):
    methods = tuple(methods or ALL_METHODS)
    per_run, merged, behavior, references = [], [], [], []
    present = {r['method'] for r in results}
    assert set(methods).issubset(present), f'Missing methods: {set(methods) - present}'
    groups = defaultdict(list)
    for r in results:
        if r['method'] not in methods:
            continue
        assert r['physical_audit_passed'] and list(r['active_objectives']) == list(GOALS[m])
        groups[r['iid']].append(r)
    for iid, group in sorted(groups.items()):
        by_method = {name: sorted([r for r in group if r['method'] == name], key=lambda r: r['seed'])
                     for name in methods}
        seeds = [r['seed'] for r in by_method[methods[0]]]
        assert len(seeds) == len(set(seeds)) and len(seeds) >= 1
        assert all([r['seed'] for r in by_method[name]] == seeds for name in methods)
        for pair in zip(*by_method.values()):
            assert all(
                r['initial_population'] == pair[0]['initial_population']
                and r['reference_directions'] == pair[0]['reference_directions']
                and r['budget_seconds'] == pair[0]['budget_seconds']
                for r in pair
            )
        ref = common_reference([points(r) for r in group], np.asarray(group[0]['scales'])[list(GOALS[m])])
        references.append(dict(
            iid=iid,
            zero_coordinates=np.flatnonzero(ref[3]).tolist(),
            front=ref[0].tolist(),
            ideal=ref[1].tolist(),
            span=ref[2].tolist(),
        ))
        for name, runs in by_method.items():
            combined = metrics(np.concatenate([points(r) for r in runs]), ref)
            run_metrics = []
            for r in runs:
                quality = metrics(points(r), ref)
                run_metrics.append(quality)
                per_run.append(dict(
                    iid=iid, seed=r['seed'], method=name, **quality,
                    batches=r.get('batch_count', len(r.get('batches', []))),
                    attempts=r.get('attempt_count', len(r.get('records', []))),
                ))
            row = dict(iid=iid, method=name, seeds=len(seeds))
            for metric, value in combined.items():
                scores = [item[metric] for item in run_metrics]
                row[f'merged_{metric}'] = value
                row[f'mean_run_{metric}'] = float(np.mean(scores))
                row[f'sd_run_{metric}'] = stdev(scores) if len(scores) > 1 else None
            merged.append(row)
            if name in ('ours', 'dr_alns', 'alns', 'alns_t') and all('step_totals' in r for r in runs):
                for step in range(1, 8):
                    q_sum = sum(r['step_totals'][step - 1][0] for r in runs)
                    count = sum(r['step_totals'][step - 1][1] for r in runs)
                    behavior.append(dict(
                        iid=iid, method=name, step=step, count=count,
                        q_ratio=q_sum / (count * int(iid.split('-')[0])) if count else None,
                    ))
    macro, tests = [], []
    for name in methods:
        mr = [r for r in merged if r['method'] == name]
        rr = [r for r in per_run if r['method'] == name]
        macro.append(dict(
            m=m, method=name, iid_count=len(mr), seeds=mr[0]['seeds'] if mr else 0,
            merged_hv=float(np.mean([r['merged_hv'] for r in mr])),
            merged_igd_plus=float(np.mean([r['merged_igd_plus'] for r in mr])),
            mean_run_hv=float(np.mean([r['hv'] for r in rr])),
            mean_run_igd_plus=float(np.mean([r['igd_plus'] for r in rr])),
            batches=float(np.mean([r['batches'] for r in rr])),
            attempts=float(np.mean([r['attempts'] for r in rr])),
        ))
    by_key = {(r['method'], r['iid']): r for r in merged}
    for aggregation in ('merged', 'mean_run'):
        family = []
        for left, right in combinations(methods, 2):
            for metric, sign in (('hv', 1), ('igd_plus', -1)):
                key = f'{aggregation}_{metric}'
                delta = np.asarray([sign * (by_key[left, i][key] - by_key[right, i][key]) for i in sorted(groups)])
                family.append(dict(
                    aggregation=aggregation, left=left, right=right, metric=metric, pairs=len(delta),
                    wins=int((delta > 1e-12).sum()), ties=int((abs(delta) <= 1e-12).sum()),
                    losses=int((delta < -1e-12).sum()), raw_p=signedrank(delta),
                ))
        tests.extend(family)
    primary = [row for row in tests if row['left'] == 'ours']
    for aggregation in ('merged', 'mean_run'):
        rows = [row for row in primary if row['aggregation'] == aggregation]
        for rival in methods:
            if rival == 'ours':
                continue
            pair = [dict(row) for row in rows if row['right'] == rival]
            holm(pair)
            by_metric = {row['metric']: row['holm_p'] for row in pair}
            for row in rows:
                if row['right'] == rival:
                    row['holm2_p'] = by_metric[row['metric']]
        holm(rows)
        for row in rows:
            row['holm10_p'] = row.pop('holm_p')
    all_pairs = [{k: v for k, v in row.items() if k not in ('holm_p', 'holm2_p', 'holm10_p')} for row in tests]
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in (
        ('macro.csv', macro), ('per_instance.csv', merged), ('per_run.csv', per_run),
        ('paired_tests_vs_ours.csv', primary), ('all_pairs_tests.csv', all_pairs),
        ('behavior.csv', behavior),
    ):
        if data:
            table(out / filename, data)
    dump(out / 'reference.json', references)
    seed_count = macro[0]['seeds'] if macro else 0
    lines = [
        f'# M={m} 六方法对照（{len(groups)} 实例 × {seed_count} 种子，Cai 2026 表 3 短预算）', '',
        f'激活目标索引 {GOALS[m]}。每个 IID 使用参评方法全部已完成种子的共同经验前沿。配对检验以 IID 为单位（n={len(groups)}）。', '',
        '|方法|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|平均批次|平均尝试|',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in macro:
        lines.append(
            f"|{r['method']}|{r['merged_hv']:.6f}|{r['merged_igd_plus']:.6f}|"
            f"{r['mean_run_hv']:.6f}|{r['mean_run_igd_plus']:.6f}|{r['batches']:.2f}|{r['attempts']:.2f}|"
        )
    lines += [
        '', '|口径|左方法|右方法|指标|左方胜/平/负|exact p|Holm-2 p|Holm-10 p|',
        '|---|---|---|---|---|---:|---:|---:|',
    ]
    for r in primary:
        lines.append(
            f"|{r['aggregation']}|{r['left']}|{r['right']}|{r['metric']}|"
            f"{r['wins']}/{r['ties']}/{r['losses']}|{r['raw_p']:.5g}|{r['holm2_p']:.5g}|{r['holm10_p']:.5g}|"
        )
    lines += ['', '逐实例、种子及步数统计见同目录 CSV。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    dump(out / 'AUDIT.json', dict(
        passed=True, m=m, runs=len(results), iids=len(groups), seeds=seed_count,
        methods=list(methods), common_initial_population=True, physical_audit=True,
        metric_dimensions=m, checkpoint_training=False,
    ))
    return dict(macro=macro, primary=primary)


def cross_summary(out, completed, scope):
    lines = [
        f'# 跨目标维度汇总（{scope}）', '',
        '每个 M 使用对应目标空间和共同参考前沿。', '',
        '|M|方法|实例数|种子数|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|',
        '|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for m in sorted(completed):
        report = completed[m]
        for r in report['macro']:
            lines.append(
                f"|{m}|{r['method']}|{r['iid_count']}|{r['seeds']}|"
                f"{r['merged_hv']:.6f}|{r['merged_igd_plus']:.6f}|"
                f"{r['mean_run_hv']:.6f}|{r['mean_run_igd_plus']:.6f}|"
            )
    lines += [
        '', '|M|口径|对手|指标|Ours 胜/平/负|Holm-10 p|',
        '|---:|---|---|---|---|---:|',
    ]
    for m in sorted(completed):
        report = completed[m]
        for r in report['primary']:
            lines.append(
                f"|{m}|{r['aggregation']}|{r['right']}|{r['metric']}|"
                f"{r['wins']}/{r['ties']}/{r['losses']}|{r['holm10_p']:.5g}|"
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / 'CROSS_M_SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
