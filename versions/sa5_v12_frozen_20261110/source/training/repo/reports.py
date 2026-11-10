from pathlib import Path
import json,csv,itertools,hashlib
import numpy as np,moocore
F=Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def paired_metrics(records):
 rows=[]
 for iid in sorted({r['iid'] for r in records}):
  subset=[r for r in records if r['iid']==iid];loaded=[(r,json.loads(Path(r['path']).read_text())) for r in subset]
  for r,d in loaded:assert d['physical_audit_passed']
  for seed in {r['seed'] for r in subset}:
   pop=[d['initial_population'] for r,d in loaded if r['seed']==seed];assert all(x==pop[0] for x in pop),'Initial populations differ'
  allf=np.unique(np.concatenate([np.asarray([p['objectives'] for p in d['archive']]) for _,d in loaded]),axis=0);pf=allf[moocore.is_nondominated(allf)];ideal=pf.min(0);span=pf.max(0)-ideal
  if iid.startswith('v5p_validation'):
   from data_contract import physical_box
   # Zero-span threshold has units of physical scales. Derive from input only.
   rr=json.loads((F/f'data/validation/{iid}.json').read_text());n=rr['n_customers'];h=max(float(rr['depot_time_window'][1]),1.);dist=np.asarray(rr['distance_matrix']);sc=np.array([n,2*n*dist.max(),h,max(h,n*max(np.asarray(rr['customer_time_windows'])[:,0].max(),0)),max(h,n*rr['max_delay'])])
  else:sc=np.asarray(json.loads((F/'evaluation_source/boxes.json').read_text())[iid]['scale'])
  zero=span/sc<=1e-12
  def norm(a):return np.where(zero,0.,(np.asarray(a)-ideal)/np.where(zero,1.,span))
  for r,d in loaded:
   x=norm([p['objectives'] for p in d['archive']]);rows.append(dict(iid=iid,n=r['n'],seed=r['seed'],method=r['method'],hv=float(moocore.hypervolume(x,ref=[1.1]*5)),igd_plus=float(moocore.igd_plus(x,ref=norm(pf))),budget=d['budget_seconds'],seconds=d['online_seconds'],batches=len(d['batches']),attempts=len(d['records'])))
 return rows

def make_report(records,out,title):
 from scipy.stats import rankdata
 out.mkdir(parents=True,exist_ok=True)
 methods=('roulette','v8','v9','v11','v12_c4','v12_conv')
 coverage={method:{(r['iid'],r['seed']) for r in records if r['method']==method} for method in methods}
 assert all(len(s)==27 for s in coverage.values()) and all(s==coverage['roulette'] for s in coverage.values())
 assert len(records)==162 and len({(r['method'],r['iid'],r['seed']) for r in records})==162
 for iid,seed in coverage['roulette']:
  dd=[json.loads(Path(r['path']).read_text()) for r in records if r['iid']==iid and r['seed']==seed]
  assert len({d['budget_seconds'] for d in dd})==1
 rows=paired_metrics(records);means=[];macro=[];tests=[];wtl=[]
 for iid in sorted({r['iid'] for r in rows}):
  for method in methods:
   rr=[r for r in rows if r['iid']==iid and r['method']==method];assert len(rr)==3
   means.append(dict(iid=iid,n=rr[0]['n'],method=method,seeds=3,**{k:float(np.mean([r[k] for r in rr])) for k in ('hv','igd_plus','batches','attempts')},**{k+'_sd':float(np.std([r[k] for r in rr],ddof=1)) for k in ('hv','igd_plus')}))
 for scope in ('all',50,150,250):
  ids=sorted({r['iid'] for r in means if scope=='all' or r['n']==scope})
  for method in methods:
   rr=[r for r in means if r['method']==method and r['iid'] in ids]
   macro.append(dict(scope=scope,method=method,instances=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('hv','igd_plus','batches','attempts')}))
  for a,b in itertools.combinations(methods,2):
   for metric in ('hv','igd_plus'):
    diff=np.array([next(r[metric] for r in means if r['iid']==iid and r['method']==a)-next(r[metric] for r in means if r['iid']==iid and r['method']==b) for iid in ids])
    nz=diff[diff!=0];ranks=rankdata(abs(nz));total=ranks.sum();observed=ranks[nz>0].sum()
    prob=1. if not len(nz) else sum(abs(sum(x*y for x,y in zip(sign,ranks))-total/2)>=abs(observed-total/2)-1e-12 for sign in itertools.product((0,1),repeat=len(nz)))/2**len(nz)
    tests.append(dict(scope=scope,a=a,b=b,metric=metric,iids=len(ids),raw_p=prob,exploratory=scope!='all'))
    good=diff if metric=='hv' else -diff;wtl.append(dict(scope=scope,a=a,b=b,metric=metric,wins=int((good>0).sum()),ties=int((good==0).sum()),losses=int((good<0).sum())))
  ts=sorted([r for r in tests if r['scope']==scope],key=lambda r:r['raw_p']);last=0.
  for i,r in enumerate(ts):last=max(last,min(1.,(30-i)*r['raw_p']));r['holm30_p']=last
 for name,data in [('per_run',rows),('per_instance',means),('macro',macro),('tests',tests),('win_tie_loss',wtl)]:
  with (out/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 receipt=[dict(**r,sha256=hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()) for r in records]
 dump(out/'summary.json',dict(macro=macro,tests=tests,records=receipt,reference='per IID six methods x three paired seeds common empirical ND; each seed scored independently'))
 dump(out/'AUDIT.json',dict(passed=True,run_metrics=162,paired_seeds=[20261104,20261105,20261106],same_initials=True,same_budgets=True,per_seed_scoring=True,holm_family=30))
 text='# '+title+'\n\n六方法相同9实例×3种子；每IID采用六方法6×3=18份档案共同经验ND，逐seed评分后计算mean/sampleSD，IID等权宏平均。检验以9个IID的seed均值为配对单位，15对×2指标为各scope独立Holm30家族。规模内3IID仅探索。该面板为已反复查看的开发测试面板；不用于选择中期或最终检查点。最终权重停止原因见TRAINING_COMPLETE.json，达到12轮上限不等于满足稳定阈值。\n\n|规模|方法|HV↑|IGD+↓|批次|尝试步数|\n|---|---|---:|---:|---:|---:|\n'
 for r in macro:text+=f"|{r['scope']}|{r['method']}|{r['hv']:.6f}|{r['igd_plus']:.6f}|{r['batches']:.2f}|{r['attempts']:.2f}|\n"
 text+='\n批次包含预算末尾部分批次，不等于16方向全部提交的完整世代。修复协同和粒度行为详见GRAIN_BEHAVIOR.md。\n'
 (out/'REPORT.md').write_text(text,encoding='utf-8')
