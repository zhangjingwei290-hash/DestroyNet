"""Four-method summary and independently normalized matched ablations."""
from collections import defaultdict
import numpy as np
from metrics import F, TOL, holm, reference, score, signedrank, table, dump
from variants import METHODS, MODE_IDS, PAIR_NAMES, REPAIRS
from pathlib import Path
import json

def behavior(d):
    n = int(d['iid'].split('-')[0])
    rows = d['records']
    assert rows
    mode = [r['mode'] if 'mode_numbering' in d else MODE_IDS[r['mode']] for r in rows]
    steps = [[r['q']/n for r in rows if r['step']==step] for step in range(1,8)]
    available = [(i, np.mean(s)) for i,s in enumerate(steps, 1) if s]
    out = dict(actions=len(rows), mean_q_ratio=float(np.mean([r['q']/n for r in rows])),
               step1_to7=float(np.mean(steps[-1])-np.mean(steps[0])) if steps[0] and steps[-1] else None,
               step_slope=float(np.polyfit(*zip(*available),1)[0]) if len(available)>1 else None)
    for k,s in enumerate(steps,1):
        out[f'step{k}_mean_q_ratio']=float(np.mean(s)) if s else None
    for k in range(3):
        out[f'mode{k}_share']=mode.count(k)/len(rows)
    for name in REPAIRS:
        out[f'{name}_share']=sum(r['repair']==name for r in rows)/len(rows)
    return out

def average(rows, keys):
    out = {}
    for k in keys:
        vals=[r[k] for r in rows if r.get(k) is not None]
        out[k]=float(np.mean(vals)) if vals else None
    return out

def aggregate(records, out):
    out=Path(out)
    boxes=json.loads((F/'evaluation_source/boxes.json').read_text(encoding='utf8'))
    groups=defaultdict(dict)
    for r in records:
        key=r['iid'],r['seed']
        assert r['method'] in METHODS and r['method'] not in groups[key]
        groups[key][r['method']]=r
    iid_runs=defaultdict(list)
    for (iid,seed),g in sorted(groups.items()):
        assert set(g)==set(METHODS)
        first=None
        for method,r in g.items():
            d=json.loads(Path(r['path']).read_text(encoding='utf8'))
            pair=d['initial_population'],d['budget_seconds']
            if first is None:first=pair
            assert pair==first and d['physical_audit_passed']
            iid_runs[iid].append((dict(iid=iid, seed=seed, method=method, **behavior(d)),
                                  np.asarray([x['objectives'] for x in d['archive']])))
    tables={}
    for methods in (METHODS,*[(METHODS[0],m) for m in METHODS[1:]]):
        runs=[]
        for iid,g in iid_runs.items():
            subset=[(r,points) for r,points in g if r['method'] in methods]
            ref=reference([p for r,p in subset],boxes[iid]['scale'])
            for r,p in subset:
                hv,igd=score(p,ref);runs.append(dict(**r,hv=hv,igd_plus=igd))
        keys=[k for k in runs[0] if k not in ('iid','seed','method')]
        means=[dict(iid=iid,method=m,**average([r for r in runs if r['iid']==iid and r['method']==m],keys))
               for iid in iid_runs for m in methods]
        macros=[]
        for scope in ('all',50,150,250):
            for m in methods:
                rows=[r for r in means if r['method']==m and (scope=='all' or r['iid'].startswith(f'{scope}-'))]
                if rows:macros.append(dict(scope=scope,method=m,instances=len(rows),**average(rows,keys)))
        tables[methods]=(runs,means,macros)
    tests=[]
    for m in METHODS[1:]:
        _,means,_=tables[METHODS[0],m]
        lookup={(r['iid'],r['method']):r for r in means}
        for scope in ('all',50,150,250):
            ids=[iid for iid in iid_runs if scope=='all' or iid.startswith(f'{scope}-')]
            if not ids:continue
            for metric,sign in [('hv',1),('igd_plus',-1)]:
                d=np.array([lookup[iid,METHODS[0]][metric]-lookup[iid,m][metric] for iid in ids])*sign
                tests.append(dict(scope=scope,ablation=m,metric=metric,instances=len(ids),raw_p=signedrank(d),
                                  wins=int((d>TOL).sum()),ties=int((abs(d)<=TOL).sum()),losses=int((d<-TOL).sum())))
    for scope in ('all',50,150,250):holm([r for r in tests if r['scope']==scope])
    for m in METHODS[1:]:
        pair=out/'pairwise_ablations'/PAIR_NAMES[m]
        rs,ms,xs=tables[METHODS[0],m]
        for name,data in [('per_run',rs),('per_instance',ms),('macro',xs),('tests',[r for r in tests if r['ablation']==m])]:
            table(pair/f'{name}.csv',data)
        table(pair/'win_tie_loss.csv',[r for r in tests if r['ablation']==m])
    runs,_,macro=tables[METHODS]; summary=out/'ablation_summary'
    table(summary/'macro.csv',macro)
    table(summary/'behavior.csv',[{k:v for k,v in r.items() if k not in ('hv','igd_plus')} for r in runs])
    lines=['# V12 Cycle 4 机理消融','',
           f'覆盖 {len(iid_runs)} 个实例、{len(groups)} 个实例×种子配对组。先按实例汇总种子，再对实例等权平均。',
           '四方法汇总采用逐实例共同参考前沿。每组消融另用该组独立参考前沿，Wilcoxon 对实例配对，每个规模范围内三组×两指标做 Holm 校正。','',
           '|范围|方法|HV|IGD+|平均 q/N|第7步减第1步|','|---|---|---:|---:|---:|---:|']
    for r in macro:
        delta=r['step1_to7']
        lines.append(f"|{r['scope']}|{r['method']}|{r['hv']:.5f}|{r['igd_plus']:.5f}|{r['mean_q_ratio']:.2%}|"+(f'{delta:+.2%}' if delta is not None else '缺少完整覆盖')+'|')
    (summary/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    dump(out/'AUDIT.json',dict(passed=True,instances=len(iid_runs),paired_groups=len(groups),runs=len(runs)))
    return dict(passed=True, runs=len(runs))
