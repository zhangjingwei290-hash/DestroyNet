"""Verify the V12 release without loading a model or running search."""
from collections import Counter, defaultdict
import ast
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / 'versions/sa5_v12_frozen_20261110'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def rows(name):
    with (V/'analysis/benchmark_45x20'/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-12), (a,b)

def exact_signedrank(diffs):
    active = sorted((abs(d), d>0) for d in diffs if abs(d)>1e-12)
    ranks=[]
    i=0
    while i<len(active):
        j=i+1
        while j<len(active) and active[j][0]==active[i][0]:
            j+=1
        ranks.extend([(i+j+1,sign) for _,sign in active[i:j]])
        i=j
    total=sum(r for r,_ in ranks)
    observed=sum(r for r,positive in ranks if positive)
    counts=[1]+[0]*total
    reachable=0
    for rank,_ in ranks:
        for n in range(reachable,-1,-1):
            counts[n+rank]+=counts[n]
        reachable+=rank
    return min(1.,2*sum(counts[:min(observed,total-observed)+1])/2**len(ranks))

def main():
    manifest=read(V/'PACKAGE_CONTENTS.json')['files']
    paths={x['path'] for x in manifest}
    assert paths=={p.relative_to(V).as_posix() for p in V.rglob('*') if p.is_file()
                   and p.name not in ('PACKAGE_CONTENTS.json','VERIFICATION.json')}
    for x in manifest:
        p=V/x['path']
        assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'], p
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'))
    declaration=read(V/'FREEZE_DECLARATION.json')
    assert sha(V/declaration['deployed'])==declaration['deployed_sha256']
    experts=declaration['experts']
    assert len(experts)==16
    for x in experts:assert sha(ROOT/x['path'])==x['sha256']
    history=read(V/'evidence/training/training_history.json')
    assert len(history)==12 and sum(x['actions'] for x in history)==393568
    assert len(list((V/'training/rollouts').rglob('*.gz')))==36

    run_rows=rows('per_run.csv')
    lookup={(r['iid'],int(r['seed']),r['method']):r for r in run_rows}
    assert len(run_rows)==len(lookup)==2700
    plan=read(V/'evidence/benchmark/plan.json')
    seen=set()
    for p in sorted((V/'results/benchmark_45x20').glob('*.gz')):
        seed=int(p.name.split('.')[0])
        groups=defaultdict(dict)
        with gzip.open(p,'rt',encoding='utf8') as f:
            for line in f:
                packed=json.loads(line)
                d=packed['result']
                iid,method=d['iid'],packed['method']
                key=iid,seed,method
                assert d['seed']==seed and d['physical_audit_passed'] and key not in seen
                seen.add(key)
                groups[iid][method]=d['initial_population']
                assert len(d['initial_population'])==16 and d['archive']
                assert all(len(x['objectives'])==5 and x['routes'] for x in d['archive'])
                close(d['budget_seconds'],plan['budgets'][iid])
                close(d['budget_seconds'],lookup[key]['budget'])
                if method!='vnd':
                    close(packed['omitted_event_counts']['records'],lookup[key]['attempts'])
        assert set(groups)==set(plan['test_ids'])
        for g in groups.values():
            assert set(g)=={'ours_v12','alns','vnd'} and g['ours_v12']==g['alns']==g['vnd']
    assert seen==set(lookup)

    means=rows('per_instance.csv')
    assert len(means)==135
    ml={(r['iid'],r['method']):r for r in means}
    for r in means:
        block=[x for x in run_rows if x['iid']==r['iid'] and x['method']==r['method']]
        assert len(block)==20
        for k in ('hv','igd_plus'):
            a=[float(x[k]) for x in block]
            close(r[k],mean(a));close(r[k+'_sd'],stdev(a))
    for r in rows('macro.csv'):
        block=[x for x in means if x['method']==r['method'] and (r['scope']=='all' or r['scope']==x['n'])]
        for k in ('hv','igd_plus'):close(r[k],mean(float(x[k]) for x in block))

    tests=rows('tests.csv')
    assert len(tests)==24
    for t in tests:
        ids=[i for i in plan['test_ids'] if t['scope']=='all' or i.split('-')[0]==t['scope']]
        k=t['metric']
        diffs=[float(ml[i,t['a']][k])-float(ml[i,t['b']][k]) for i in ids]
        close(t['raw_p'],exact_signedrank(diffs))
    for scope in {t['scope'] for t in tests}:
        group=sorted((t for t in tests if t['scope']==scope),key=lambda t:float(t['raw_p']))
        corrected=0.
        for i,t in enumerate(group):
            corrected=max(corrected,min(1.,(len(group)-i)*float(t['raw_p'])))
            close(t['holm_p'],corrected)

    expected={'development_9x3':54,'ablation_smoke':12}
    for stage,count in expected.items():
        seen=set()
        for p in (V/'results'/stage).glob('*.gz'):
            with gzip.open(p,'rt',encoding='utf8') as f:
                for line in f:
                    row=json.loads(line)
                    d=row['result']
                    assert d['physical_audit_passed'] and len(d['initial_population'])==16
                    seen.add((row['method'],d['iid'],d['seed']))
        assert len(seen)==count
    out=dict(passed=True,package_files=len(manifest),experts=16,benchmark_runs=2700,
             benchmark_matched_pairs=900,development_v12_runs=54,technical_ablation_runs=12,
             training_rollouts=36,training_actions=393568,exact_holm_tests=24,
             training_or_search_executed=False)
    print(json.dumps(out,ensure_ascii=False))

if __name__=='__main__':
    main()
