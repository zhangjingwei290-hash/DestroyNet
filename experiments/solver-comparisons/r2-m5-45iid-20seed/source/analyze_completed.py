"""Shared empirical references: pooled archives and own-seed mean/SD separately."""
from campaign_common import ROOT,read,write,sha,check_lock,paths,source_manifest_path
from pathlib import Path
import argparse,csv,gzip,json,statistics,itertools,math
import psutil,numpy as np,moocore
psutil.Process().cpu_affinity([14,15])
from baseline_summary import exact_signed_rank
NAMES={'heuristic':'MOEA/D–ALNS','alns_tuned':'MOEA/D–ALNS-T','step5_stage2_r2':'MOEA/D–DPR','vnd':'MOEA/D–VND','alns_random_q':'MOEA/D–ALNS-UQ'}
def csvout(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--through',choices=['vnd','alns_random_q'],required=True);a=ap.parse_args();plan=read(ROOT/'plan.json');check_lock()
 methods=['heuristic','alns_tuned','step5_stage2_r2','vnd']+(['alns_random_q'] if a.through=='alns_random_q' else []);new=[m for m in methods if m in ['vnd','alns_random_q']];frozen=Path(plan['frozen_package_root']);ids=plan['test_ids'];seeds=plan['search_seeds'];out=ROOT/'analysis'/a.through;out.mkdir(exist_ok=True,parents=True)
 for method in new:
  for seed in seeds:assert read(ROOT/'evaluation'/method/'audits'/f'seed_{seed}.json')['passed']
 metrics=[];table=[];pooled=[];geometries={}
 for iid in ids:
  reports={}
  for method in methods[:3]:
   with gzip.open(frozen/'results/compact_reports'/method/f'{iid}.jsonl.gz','rt',encoding='utf-8') as f:
    for line in f:
     d=json.loads(line)['report'];reports[method,d['seed']]=np.asarray([x['objectives'] for x in d['archive']],dtype=float);scale=d['physical_scale']
  for method in new:
   for seed in seeds:d=read(paths(method,iid,seed)[1]);reports[method,seed]=np.asarray([x['objectives'] for x in d['archive']],dtype=float)
  assert len(reports)==len(methods)*20
  allpoints=np.unique(np.concatenate(list(reports.values())),axis=0);pf=allpoints[moocore.is_nondominated(allpoints)];ideal=pf.min(0);span=pf.max(0)-ideal;zero=span/np.asarray(scale)<=1e-12
  def transform(F):return np.where(zero,0.,(F-ideal)/np.where(zero,1.,span))
  ref=transform(pf);geometries[iid]=dict(ideal=ideal.tolist(),nadir=pf.max(0).tolist(),zero_coordinates=np.flatnonzero(zero).tolist(),reference=[1.1]*5,normalized_reference_pf=ref.tolist())
  for method in methods:
   local=[]
   for seed in seeds:
    F=transform(reports[method,seed]);r=dict(iid=iid,n=int(iid.split('-')[0]),method=method,seed=seed,hv=float(moocore.hypervolume(F,ref=[1.1]*5)),igd_plus=float(moocore.igd_plus(F,ref=ref)));metrics.append(r);local.append(r)
   merged=np.unique(np.concatenate([reports[method,s] for s in seeds]),axis=0);nd=merged[moocore.is_nondominated(merged)];F=transform(nd)
   pooled.append(dict(iid=iid,n=int(iid.split('-')[0]),method=method,seeds=20,pooled_nd_points=len(nd),hv=float(moocore.hypervolume(F,ref=[1.1]*5)),igd_plus=float(moocore.igd_plus(F,ref=ref))))
   row=dict(iid=iid,n=int(iid.split('-')[0]),method=method,seeds=20)
   for k in ['hv','igd_plus']:row[k+'_mean']=statistics.mean(x[k] for x in local);row[k+'_sample_sd']=statistics.stdev(x[k] for x in local)
   table.append(row)
  print('Empirical geometry and metrics:',iid,flush=True)
 lookup={(x['iid'],x['method']):x for x in table};px={(x['iid'],x['method']):x for x in pooled};run={(x['iid'],x['method'],x['seed']):x for x in metrics};tests=[];macro=[]
 for scope in ['overall',50,150,250]:
  chosen=[i for i in ids if scope=='overall' or int(i.split('-')[0])==scope]
  for method in methods:
   row=dict(scope=scope,method=method,iids=len(chosen),seeds=20)
   for k in ['hv','igd_plus']:
    row['pooled_'+k]=statistics.mean(px[i,method][k] for i in chosen);row['own_seed_'+k+'_mean']=statistics.mean(lookup[i,method][k+'_mean'] for i in chosen);row['macro_seed_'+k+'_sample_sd']=statistics.stdev(statistics.mean(run[i,method,s][k] for i in chosen) for s in seeds)
   macro.append(row)
  for aggregation in ['pooled','own_seed_mean']:
   family=[]
   for baseline in methods:
    if baseline=='step5_stage2_r2':continue
    for k in ['hv','igd_plus']:
     factor=1 if k=='hv' else -1;data=px if aggregation=='pooled' else lookup;key=k if aggregation=='pooled' else k+'_mean'
     ds=[factor*(data[i,'step5_stage2_r2'][key]-data[i,baseline][key]) for i in chosen];e=exact_signed_rank(ds);total=len([d for d in ds if abs(d)>1e-12]);rs=total*(total+1)/2;rp=(1+e['rank_biserial'])*rs/2
     family.append(dict(scope=scope,aggregation=aggregation,baseline=baseline,target='step5_stage2_r2',metric=k,iid_wins=sum(d>1e-12 for d in ds),iid_ties=sum(abs(d)<=1e-12 for d in ds),iid_losses=sum(d< -1e-12 for d in ds),R_plus=rp,R_minus=rs-rp,**e))
   previous=0
   for j,t in enumerate(sorted(family,key=lambda x:x['p'])):previous=max(previous,min(1.,(len(family)-j)*t['p']));t['p_holm']=previous;t['family_size']=len(family)
   tests+=family
 for fn,rows in [('per_run_metrics.csv',metrics),('main_table.csv',table),('pooled_per_instance.csv',pooled),('macro.csv',macro),('comparisons.csv',tests)]:csvout(out/fn,rows)
 summary=dict(scope=plan['scope'],methods=methods,new_searches=900*len(new),reused_searches=2700,reference='all included methods x20 seed final archives per IID joint empirical ND; HVref1.1^5,zero-span-relative1e-12,no clipping',primary='pooled method archives;20-search-seed cumulative quality',secondary='own-seed archives scored independently;mean/sampleSD',statistics='45pairedIID;exact conditional signed-rank,R2 vs everybaseline xHV/IGD+,Holm per scope/aggregation;primary andsecondary families distinct',macro=macro,tests=tests,geometry=geometries,limitations=['same desktop, later host-load epoch than R2','old outer fixed physical scalar and pymoo replacement differs from R2 dynamic scalar/gainTop2','random q uses exact same original ALNS-T support/update; only conditional q-selection rule changes','one R2 training seed,20 searchseeds;45 instances inspected,12 used selection;not blind/OOD'])
 summary['engineering_repair']=read(ROOT/'ENGINEERING_AMENDMENT.json')
 summary['source_manifest_sha256']=sha(source_manifest_path())
 write(out/'summary.json',summary)
 lines=['# 最新全量比较：'+a.through,'','各方法45实例×20搜索seed；本表累计档案与单seed指标分开。采用本次方法集合的共同经验前沿，不直接混用旧参考数值。','','|方法|累计档案HV↑|累计档案IGD+↓|单seed HV均值|单seed IGD+均值|','|---|---:|---:|---:|---:|']
 for r in macro:
  if r['scope']=='overall':lines.append(f"|{NAMES[r['method']]}|{r['pooled_hv']:.8f}|{r['pooled_igd_plus']:.8f}|{r['own_seed_hv_mean']:.8f}|{r['own_seed_igd_plus_mean']:.8f}|")
 lines+=['','|口径|本文方法对比|指标|胜/平/负|R+|R−|原始p|Holm p|','|---|---|---|---|---:|---:|---:|---:|']
 for t in tests:
  if t['scope']=='overall':lines.append(f"|{t['aggregation']}|{NAMES[t['baseline']]}|{t['metric']}|{t['iid_wins']}/{t['iid_ties']}/{t['iid_losses']}|{t['R_plus']:.1f}|{t['R_minus']:.1f}|{t['p']:.8g}|{t['p_holm']:.8g}|")
 lines+=['','逐实例20seed均值/样本SD见main_table.csv；累计档案逐IID见pooled_per_instance.csv。','',*['- '+s for s in summary['limitations']]]
 lines+=['','工程事件：VND第二seed搜索已完成后，审计中浮点运算顺序与原搜索不同而停止。审计改为与原搜索一致的先归一化后乘权重；全部既有90次搜索重新审计后复用，未修改搜索接受规则、原始结果或预算。证据及有效源码锁见ENGINEERING_AMENDMENT.json。']
 (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
 # Independent summary checks of the derived quantities, never rerun solver.
 for row in table:
  for k in ['hv','igd_plus']:
   vals=[run[row['iid'],row['method'],s][k] for s in seeds];assert math.isclose(statistics.mean(vals),row[k+'_mean'],abs_tol=1e-12) and math.isclose(statistics.stdev(vals),row[k+'_sample_sd'],abs_tol=1e-12)
 from scipy.stats import wilcoxon
 for t in tests:
  chosen=[i for i in ids if t['scope']=='overall' or int(i.split('-')[0])==t['scope']];data=px if t['aggregation']=='pooled' else lookup;key=t['metric'] if t['aggregation']=='pooled' else t['metric']+'_mean';ds=[data[i,'step5_stage2_r2'][key]-data[i,t['baseline']][key] for i in chosen]
  if all(abs(x)>1e-12 for x in ds) and len(set(abs(x) for x in ds))==len(ds):assert math.isclose(wilcoxon(ds,method='exact').pvalue,t['p'],abs_tol=1e-12)
 write(out/'AUDIT.json',dict(passed=True,derived_metrics=len(metrics),iid_rows=len(table),pooled_rows=len(pooled),tests=len(tests),all_new_raw_seed_audits_passed=True,source_lock_passed=True,models_loaded=False,new_solver_searches=0))
 print('Analysis complete and verified',out,flush=True)
if __name__=='__main__':main()
