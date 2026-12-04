"""Per-run HV/IGD+ only; independent archive audit and instance-level paired tests."""
import csv,json
from pathlib import Path
import numpy as np
import moocore
from scipy.stats import rankdata


def exact_signed_rank(delta):
    # Exact conditional sign distribution, O(n^3), not exponential enumeration.
    delta=np.asarray(delta,dtype=float)
    delta=delta[np.abs(delta)>1e-12]
    if not len(delta):return dict(W=0.,p=1.,rank_biserial=0.)
    ranks=rankdata(np.abs(delta),method='average')
    r2=np.rint(2*ranks).astype(int);total=int(r2.sum());positive=int(r2[delta>0].sum())
    observed=min(positive,total-positive)
    counts=[0]*(total+1);counts[0]=1;upto=0
    for rank in r2:
        rank=int(rank)
        for s in range(upto,-1,-1):counts[s+rank]+=counts[s]
        upto+=rank
    extreme=sum(c for s,c in enumerate(counts) if min(s,total-s)<=observed)
    return dict(W=observed/2,p=extreme/(2**len(delta)),rank_biserial=(2*positive-total)/total)


def csv_write(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(root):
    from bench import read,write,metric_geometry,assert_block,Pool,read_report,sha
    from run import load_config
    root=Path(root);plan=read(root/'plan.json');ids=plan['test_ids'];seeds=plan['search_seeds'];methods=plan['methods']
    expected={f'{i}_seed{s}_{m}.json' for i in ids for s in seeds for m in methods}
    files=list((root/'results').glob('*.json'))
    if {p.name for p in files}!=expected:raise ValueError('Raw reports missing or unexpected')
    pool=Pool(load_config(root/'eval_config.json'),plan)
    metrics=[];table=[];paired=[];curves=[];audit_count=0;initial_count=0
    for ii,iid in enumerate(ids):
        data={(s,m):read_report(root/'results'/f'{iid}_seed{s}_{m}.json') for s in seeds for m in methods}
        inst=pool.load(iid)[0]
        for s in seeds:
            assert_block([data[s,m] for m in methods])
            for routes,obj in zip(data[s,methods[0]]['initial_population']['routes'],data[s,methods[0]]['initial_population']['objectives']):
                sol=pool.api.Solution([pool.api.Route(list(r)) for r in routes])
                if not pool.api.feasible(sol,inst):raise ValueError('Infeasible initial solution')
                np.testing.assert_allclose(pool.api.evaluate(sol,inst).to_array(),obj,atol=1e-7,rtol=0);initial_count+=1
        for (s,m),r in data.items():
            if (r['iid'],r['seed'],r['method'],r['checkpoint_sha256'])!=(iid,s,m,plan['checkpoint_sha256']):raise ValueError('Identity changed')
            if r['budget_seconds']!=read(root/'eval_config.json')['solve_seconds_by_instance'][iid]:raise ValueError('Budget mismatch')
            if m=='alns_tuned' and r['parameters']!=plan['selected_parameters'][m]:raise ValueError('ALNS parameters changed')
            for p in r['archive']:
                sol=pool.api.Solution([pool.api.Route(list(x)) for x in p['routes']])
                if not pool.api.feasible(sol,inst):raise ValueError('Infeasible archive')
                np.testing.assert_allclose(pool.api.evaluate(sol,inst).to_array(),p['objectives'],atol=1e-7,rtol=0);audit_count+=1
        transform,pf,geometry=metric_geometry(list(data.values()))
        raw_all=np.concatenate([np.asarray([p['objectives'] for p in r['archive']]) for r in data.values()])
        geometry['raw_span_on_zero_coordinates']={str(k+1):float(np.ptp(raw_all[:,k])) for k in geometry['zero_span_objectives']}
        write(root/'references'/f'{iid}.json',dict(**geometry,empirical_reference=pf.tolist(),source='Joint ND of both methods x all20 seed final archives; empirical, not true PF.'))
        for m in methods:
            local=[]
            for s in seeds:
                r=data[s,m];a=transform(np.asarray([p['objectives'] for p in r['archive']]))
                row=dict(iid=iid,seed=s,method=m,hv=float(moocore.hypervolume(a,ref=[1.1]*5)),igd_plus=float(moocore.igd_plus(a,ref=pf)),search_seconds=r['search_seconds'],inference_seconds=r['inference_seconds'],archive_size=len(r['archive']))
                metrics.append(row);local.append(row)
                for fraction in (.1,.25,.5,.75,1.):
                    points=[p['objectives'] for p in r['point_events'] if p['seconds']<=r['budget_seconds']*fraction]
                    hv=float(moocore.hypervolume(transform(np.asarray(points)),ref=[1.1]*5)) if points else 0.
                    curves.append(dict(iid=iid,seed=s,method=m,budget_fraction=fraction,hv=hv))
            table.append(dict(iid=iid,n=inst.n_customers,method=m,hv_mean=float(np.mean([r['hv'] for r in local])),hv_sd=float(np.std([r['hv'] for r in local],ddof=1)),igd_plus_mean=float(np.mean([r['igd_plus'] for r in local])),igd_plus_sd=float(np.std([r['igd_plus'] for r in local],ddof=1)),zero_span_objectives=','.join(str(i+1) for i in geometry['zero_span_objectives'])))
        ix={(r['seed'],r['method']):r for r in metrics if r['iid']==iid}
        for s in seeds:
            b,v=ix[s,'alns_tuned'],ix[s,'v5_meta_frozen']
            paired.append(dict(iid=iid,seed=s,alns_hv=b['hv'],v5_hv=v['hv'],hv_delta=v['hv']-b['hv'],alns_igd_plus=b['igd_plus'],v5_igd_plus=v['igd_plus'],igd_plus_delta=v['igd_plus']-b['igd_plus']))
        print(f'AUDIT {ii+1}/{len(ids)} {iid}',flush=True)
    lookup={(r['iid'],r['method']):r for r in table}
    summary=dict(scope=plan['scope'],raw_runs=len(files),paired_blocks=len(paired),instances=len(ids),seeds=seeds,methods={},tests=[],metrics=plan['reference'],statistics=plan['statistics'],limitations=plan['limitations'])
    for m in methods:summary['methods'][m]={k:float(np.mean([r[k] for r in table if r['method']==m])) for k in ('hv_mean','igd_plus_mean')}
    for key,sign in [('hv_mean',1),('igd_plus_mean',-1)]:
        delta=np.array([lookup[i,'v5_meta_frozen'][key]-lookup[i,'alns_tuned'][key] for i in ids])*sign
        summary['tests'].append(dict(metric=key,positive_favors='V5',**exact_signed_rank(delta),wins_ties_losses=[int((delta>1e-12).sum()),int((abs(delta)<=1e-12).sum()),int((delta< -1e-12).sum())],mean_advantage=float(delta.mean())))
    prev=0.
    for j,k in enumerate(sorted(range(2),key=lambda k:summary['tests'][k]['p'])):
        prev=max(prev,min(1.,(2-j)*summary['tests'][k]['p']));summary['tests'][k]['holm_p_two_endpoints']=prev
    for name,digest in read(root/'source_manifest.json').items():
        if sha(root/name)!=digest:raise ValueError('Frozen source changed '+name)
    for iid,digest in plan['input_sha256'].items():
        if sha(root/'inputs'/f'{iid}.json')!=digest:raise ValueError('Input changed')
    if sha(root/'checkpoints/meta_complete.pt')!=plan['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    write(root/'AUDIT.json',dict(passed=True,raw_runs=len(files),paired_blocks=len(paired),instances=len(ids),search_seeds=len(seeds),archive_entries_recomputed=audit_count,initial_population_individuals_recomputed=initial_count,source_input_checkpoint_verified=True,reuse=read(root/'reuse_receipt.json')))
    for name,rows in [('main_table.csv',table),('paired_results.csv',paired),('per_run_metrics.csv',metrics),('hv_time_curves.csv',curves)]:csv_write(root/name,rows)
    write(root/'summary.json',summary)
    lines=['# Notebook: frozen V5 vs selected ALNS, 45 instances x20 seeds','','Each seed is scored separately using the shared per-instance geometry. Main table contains20-seed mean and sample SD. No pooled archive HV is computed.','','| Method | Mean HV | Mean IGD+ |','|---|---:|---:|']
    for m,v in summary['methods'].items():lines.append(f"| {m} | {v['hv_mean']:.8f} | {v['igd_plus_mean']:.8f} |")
    lines+=['','| Metric | W | Raw p | Holm p | V5 wins/ties/losses |','|---|---:|---:|---:|---|']
    for t in summary['tests']:lines.append(f"| {t['metric']} | {t['W']} | {t['p']:.9g} | {t['holm_p_two_endpoints']:.9g} | {t['wins_ties_losses']} |")
    lines+=['','Paired signed-rank uses45 instance means, not900 independent pairs. Related instances and repeated benchmark inspection limit inference.','','## Limitations',*['- '+x for x in plan['limitations']],'','All archives, initial populations, result identities, budgets, configuration and frozen bindings verified; see AUDIT.json.']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return summary
