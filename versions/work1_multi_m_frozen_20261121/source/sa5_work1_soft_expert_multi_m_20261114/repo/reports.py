"""Metrics in the selected M-dimensional space with paired IID comparisons."""
from collections import defaultdict
from itertools import combinations
from statistics import stdev
import numpy as np
import moocore

from settings import GOALS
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
        return np.where(zero, 0., (x-ideal)/np.where(zero, 1., span))
    x = normalize(values)
    return dict(hv=float(moocore.hypervolume(x, ref=[1.1]*len(ideal))),
                igd_plus=float(moocore.igd_plus(x, ref=normalize(front))))


def report_dimension(results, out, m):
    per_run, merged, behavior, references = [], [], [], []
    groups = defaultdict(list)
    for r in results:
        assert r['physical_audit_passed'] and r['active_objectives'] == list(GOALS[m])
        groups[r['iid']].append(r)
    methods = sorted({r['method'] for r in results})
    for iid, group in sorted(groups.items()):
        by_method = {name: sorted([r for r in group if r['method'] == name], key=lambda r:r['seed'])
                     for name in methods}
        seeds = [r['seed'] for r in by_method[methods[0]]]
        assert len(seeds) == len(set(seeds))
        assert all([r['seed'] for r in by_method[name]] == seeds for name in methods)
        for pair in zip(*by_method.values()):
            assert all(r['initial_population'] == pair[0]['initial_population'] and
                       r['reference_directions'] == pair[0]['reference_directions'] and
                       r['budget_seconds'] == pair[0]['budget_seconds'] for r in pair)
        ref = common_reference([points(r) for r in group], np.asarray(group[0]['scales'])[list(GOALS[m])])
        references.append(dict(iid=iid, zero_coordinates=np.flatnonzero(ref[3]).tolist(),
                               front=ref[0].tolist(), ideal=ref[1].tolist(), span=ref[2].tolist()))
        for name, runs in by_method.items():
            combined = metrics(np.concatenate([points(r) for r in runs]), ref)
            run_metrics = []
            for r in runs:
                quality = metrics(points(r), ref)
                run_metrics.append(quality)
                per_run.append(dict(iid=iid, seed=r['seed'], method=name, **quality,
                                    batches=len(r['batches']), attempts=sum(s['attempts'] for s in r['per_direction'])))
            row = dict(iid=iid, method=name, seeds=len(seeds))
            for metric, value in combined.items():
                scores = [item[metric] for item in run_metrics]
                row[f'merged_{metric}'] = value
                row[f'mean_run_{metric}'] = float(np.mean(scores))
                row[f'sd_run_{metric}'] = stdev(scores) if len(scores) > 1 else None
            merged.append(row)
            if name != 'vnd':
                for step in range(1, 8):
                    ratios = [x['q']/int(iid.split('-')[0]) for r in runs for x in r['records']
                              if x['step'] == step and not x['late']]
                    behavior.append(dict(iid=iid, method=name, step=step, count=len(ratios),
                                         q_ratio=float(np.mean(ratios)) if ratios else None))
    macro, tests = [], []
    for name in methods:
        mr = [r for r in merged if r['method'] == name]
        rr = [r for r in per_run if r['method'] == name]
        macro.append(dict(m=m, method=name, iid_count=len(mr),
                          merged_hv=float(np.mean([r['merged_hv'] for r in mr])),
                          merged_igd_plus=float(np.mean([r['merged_igd_plus'] for r in mr])),
                          mean_run_hv=float(np.mean([r['hv'] for r in rr])),
                          mean_run_igd_plus=float(np.mean([r['igd_plus'] for r in rr])),
                          batches=float(np.mean([r['batches'] for r in rr])),
                          attempts=float(np.mean([r['attempts'] for r in rr]))))
    by_key = {(r['method'],r['iid']): r for r in merged}
    for aggregation in ('merged', 'mean_run'):
        family = []
        for left, right in combinations(methods, 2):
            for metric, sign in (('hv', 1), ('igd_plus', -1)):
                key = f'{aggregation}_{metric}'
                delta = np.asarray([sign*(by_key[left,i][key]-by_key[right,i][key]) for i in sorted(groups)])
                family.append(dict(aggregation=aggregation,left=left,right=right,metric=metric,pairs=len(delta),
                                   wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),
                                   losses=int((delta< -1e-12).sum()),raw_p=signedrank(delta)))
        holm(family)
        tests.extend(family)
    for filename, data in (('macro.csv',macro),('per_instance.csv',merged),('per_run.csv',per_run),
                           ('paired_tests.csv',tests),('behavior.csv',behavior)):
        if data:
            table(out/filename, data)
    dump(out/'reference.json', references)
    lines = [f'# M={m} 三方法对照', '',
             f'激活目标索引 {GOALS[m]}。每个 IID 使用三方法全部种子的共同经验前沿。配对检验以 IID 为单位。合并档案和单次运行均值分别组成一个 Holm 校正族，各含六项双侧检验。单次标准差为样本标准差，单种子时留空。', '',
             '|方法|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|平均批次|平均尝试|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in macro:
        lines.append(f"|{r['method']}|{r['merged_hv']:.6f}|{r['merged_igd_plus']:.6f}|{r['mean_run_hv']:.6f}|{r['mean_run_igd_plus']:.6f}|{r['batches']:.2f}|{r['attempts']:.2f}|")
    lines += ['', '|口径|左方法|右方法|指标|左方胜/平/负|exact p|Holm p|',
              '|---|---|---|---|---|---:|---:|']
    for r in tests:
        lines.append(f"|{r['aggregation']}|{r['left']}|{r['right']}|{r['metric']}|{r['wins']}/{r['ties']}/{r['losses']}|{r['raw_p']:.5g}|{r['holm_p']:.5g}|")
    lines += ['', '逐实例、种子及步数统计见同目录 CSV。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    dump(out/'AUDIT.json', dict(passed=True, m=m, runs=len(results), iids=len(groups),
                                common_initial_population=True, physical_audit=True,
                                metric_dimensions=m, checkpoint_training=False))
    return macro


def cross_summary(out, completed, scope):
    lines = [f'# 跨目标维度汇总（{scope}）', '',
             '每个 M 使用对应目标空间和共同参考前沿。', '',
             '|M|方法|实例数|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|',
             '|---:|---|---:|---:|---:|---:|']
    for m, rows in completed.items():
        for r in rows:
            lines.append(f"|{m}|{r['method']}|{r['iid_count']}|{r['merged_hv']:.6f}|{r['merged_igd_plus']:.6f}|{r['mean_run_hv']:.6f}|")
    (out/'CROSS_M_SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
