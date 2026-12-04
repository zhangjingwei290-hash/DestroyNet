"""Per-seed Pareto indicators and exact IID-paired tests for three methods."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import csv,json,math
import numpy as np
import moocore

METHODS=('ours_v12','alns','vnd')
PAIR_NAMES={('ours_v12','alns'):'ours_vs_alns',('ours_v12','vnd'):'ours_vs_vnd',('alns','vnd'):'alns_vs_vnd'}
OPS=('relocate','swap','2opt','2opt_star')
TOL=1e-12
F=Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')

def dump(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)

def table(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def signedrank(diff):
 """Conditional exact two-sided signed rank, including tied average ranks."""
 d=np.asarray(diff,dtype=float);d=d[np.abs(d)>TOL]
 if not len(d):return 1.
 a=np.abs(d);order=np.argsort(a,kind='stable');ranks=np.empty(len(d),dtype=int);i=0
 while i<len(d):
  j=i+1
  while j<len(d) and a[order[j]]==a[order[i]]:j+=1
  ranks[order[i:j]]=i+j+1;i=j
 observed=int(ranks[d>0].sum());total=int(ranks.sum());tail=min(observed,total-observed)
 counts=[0]*(total+1);counts[0]=1;reached=0
 for rank in ranks:
  rank=int(rank)
  for x in range(reached,-1,-1):counts[x+rank]+=counts[x]
  reached+=rank
 return min(1.,2*sum(counts[:tail+1])/2**len(d))

def holm(rows):
 last=0.;m=len(rows)
 for i,row in enumerate(sorted(rows,key=lambda r:r['raw_p'])):
  last=max(last,min(1.,(m-i)*row['raw_p']));row['holm_p']=last

def behavior(d):
 stats=d['per_direction'];attempts=sum(x['attempts'] for x in stats);accepted=sum(x['accepted'] for x in stats);improvements=sum(x['improvements'] for x in stats)
 r=dict(batches=len(d['batches']),attempts=attempts,accepted=accepted,improvements=improvements,acceptance_rate=accepted/max(1,attempts),improvement_rate=improvements/max(1,attempts))
 rec=d.get('records',[])
 nq=len(d['adaptive_weights'][0]['destroy'])//4 if d.get('adaptive_weights') and d['method']=='alns' else 1
 for mode in range(3):r[f'mode{mode}_calls']=sum(x.get('mode')==mode for x in rec)
 for name in ('greedy','regret2','regret3','noisy_greedy'):r[f'repair_{name}_calls']=sum(x.get('repair')==name for x in rec)
 for kind in range(4):r[f'destroy{kind}_calls']=sum(x.get('destroy_index') is not None and int(x['destroy_index'])//nq==kind for x in rec)
 sessions=d.get('vnd_sessions',[])
 for op in OPS:
  r[f'vnd_{op}_calls']=sum(x.get('calls_by_op',{}).get(op,0) for x in sessions)
  r[f'vnd_{op}_accepts']=sum(x.get('accepts_by_op',{}).get(op,0) for x in sessions)
 r['vnd_local_optimum_sessions']=sum(bool(x.get('local_optimum')) for x in sessions)
 r['vnd_deadline_sessions']=sum(x.get('stop_reason')=='deadline' for x in sessions)
 return r

def reference(points,scales):
 a=np.unique(np.concatenate(points),axis=0);pf=a[moocore.is_nondominated(a)];ideal=pf.min(0);span=pf.max(0)-ideal;zero=span/np.asarray(scales)<=TOL
 return dict(pf=pf,ideal=ideal,span=span,zero=zero)

def score(points,ref):
 def norm(x):return np.where(ref['zero'],0.,(np.asarray(x)-ref['ideal'])/np.where(ref['zero'],1.,ref['span']))
 x=norm(points)
 return float(moocore.hypervolume(x,ref=[1.1]*5)),float(moocore.igd_plus(x,ref=norm(ref['pf'])))

def reduce_rows(rows):
 means=[];metrics=('hv','igd_plus','batches','attempts','acceptance_rate','improvement_rate')
 for iid in sorted({x['iid'] for x in rows}):
  for method in sorted({x['method'] for x in rows}):
   group=[x for x in rows if x['iid']==iid and x['method']==method]
   if not group:continue
   r=dict(iid=iid,n=group[0]['n'],method=method,seeds=len(group))
   for k in metrics:r[k]=float(np.mean([x[k] for x in group]))
   for k in ('hv','igd_plus'):r[k+'_sd']=float(np.std([x[k] for x in group],ddof=1)) if len(group)>1 else None
   means.append(r)
 macro=[]
 for scope in ('all',50,150,250):
  for method in sorted({x['method'] for x in means}):
   group=[x for x in means if x['method']==method and (scope=='all' or x['n']==scope)]
   if group:macro.append(dict(scope=scope,method=method,instances=len(group),**{k:float(np.mean([x[k] for x in group])) for k in metrics}))
 return means,macro

def paired_tests(means,reference_name):
 tests=[];wtl=[]
 for scope in ('all',50,150,250):
  ids=sorted({x['iid'] for x in means if scope=='all' or x['n']==scope})
  if not ids:continue
  lookup={(x['iid'],x['method']):x for x in means}
  for a,b in combinations(METHODS,2):
   for metric in ('hv','igd_plus'):
    diff=[lookup[iid,a][metric]-lookup[iid,b][metric] for iid in ids]
    tests.append(dict(reference=reference_name,scope=scope,a=a,b=b,metric=metric,iids=len(ids),raw_p=signedrank(diff),family_size=6))
    good=np.asarray(diff)*(1 if metric=='hv' else -1)
    wtl.append(dict(reference=reference_name,scope=scope,a=a,b=b,metric=metric,iids=len(ids),wins=int((good>TOL).sum()),ties=int((np.abs(good)<=TOL).sum()),losses=int((good<-TOL).sum())))
  holm([x for x in tests if x['scope']==scope])
 return tests,wtl

def write_report(out,rows,means,macro,tests,wtl,title,refs,notes):
 out.mkdir(parents=True,exist_ok=True)
 for name,data in [('per_run',rows),('per_instance',means),('macro',macro),('tests',tests),('win_tie_loss',wtl)]:table(out/f'{name}.csv',data)
 dump(out/'references.json',refs)
 dump(out/'summary.json',dict(macro=macro,tests=tests,win_tie_loss=wtl,notes=notes))
 text=f'# {title}\n\n逐 IID 建共同经验非支配参考集，每个 seed 的独立档案分别计算 HV/IGD+，再计算 IID 内 mean/sampleSD；宏平均对 IID 等权。HV 参考点为归一化后的 (1.1)^5，零跨度阈值为物理尺度的 1e-12。单 seed 的 sampleSD 留空。\n\n'
 text+='每个参考口径、每个 scope 独立对三组方法 × 两项指标执行 Holm6 校正。双侧 Wilcoxon 使用 IID 的 seed 均值，零差阈值 1e-12；采用条件精确秩和分布，包含平均秩并列。不同 pair 的参考集各自独立，跨 pair 的 HV/IGD+ 数值不横比。批次数包含预算末尾的部分批次。\n\n'
 text+='|参考|规模|方法|HV↑|IGD+↓|批次|动作数|接受率|改进率|\n|---|---|---|---:|---:|---:|---:|---:|---:|\n'
 for r in macro:text+=f"|{r.get('reference','three_way')}|{r['scope']}|{r['method']}|{r['hv']:.6f}|{r['igd_plus']:.6f}|{r['batches']:.2f}|{r['attempts']:.2f}|{r['acceptance_rate']:.4f}|{r['improvement_rate']:.4f}|\n"
 text+='\n'+notes+'\n'
 (out/'REPORT.md').write_text(text,encoding='utf8')
 dump(out/'AUDIT.json',dict(passed=True,per_seed_scoring=True,iid_weighted_macro=True,holm_family=6,independent_pair_references=True,rows=len(rows)))

def aggregate(records,out,title='V12 / ALNS / VND full benchmark'):
 out=Path(out);records=[dict(r) for r in records];seen=set();groups=defaultdict(dict)
 for r in records:
  assert r['method'] in METHODS
  key=(r['iid'],int(r['seed']),r['method']);assert key not in seen;seen.add(key);groups[(key[0],key[1])][key[2]]=r
 complete={k:v for k,v in groups.items() if set(v)==set(METHODS)}
 if not complete:raise ValueError('No complete three-method paired IID/seed group')
 used=[r for v in complete.values() for r in v.values()];byiid=defaultdict(list)
 for r in used:byiid[r['iid']].append(r)
 boxes=json.loads((F/'evaluation_source/boxes.json').read_text()) if F.exists() else {}
 three=[];pairrows={pair:[] for pair in PAIR_NAMES};refs_three=[];refs_pair={pair:[] for pair in PAIR_NAMES};beh=[];receipts=[]
 for iid,rr in sorted(byiid.items()):
  loaded=[];initials={};budgets={}
  for r in rr:
   d=json.loads(Path(r['path']).read_text());assert d['physical_audit_passed'];seed=int(r['seed']);initial=d['initial_population']
   if seed in initials:assert initials[seed]==initial
   else:initials[seed]=initial
   if seed in budgets:assert budgets[seed]==d['budget_seconds']
   else:budgets[seed]=d['budget_seconds']
   info=dict(iid=iid,n=int(r.get('n',iid.split('-')[0])),seed=seed,method=r['method'],budget=d['budget_seconds'],seconds=d['online_seconds'],**behavior(d))
   beh.append(info.copy());loaded.append((info,np.asarray([p['objectives'] for p in d['archive']],float)));receipts.append(dict(iid=iid,seed=seed,method=r['method'],path=str(r['path']),archive_points=len(d['archive'])))
   del d
  scales=boxes[iid]['scale'] if iid in boxes else np.ones(5)
  joint=reference([x[1] for x in loaded],scales)
  def receipt(ref):return dict(iid=iid,ideal=ref['ideal'].tolist(),span=ref['span'].tolist(),zero_coordinates=np.flatnonzero(ref['zero']).tolist(),reference_pf=ref['pf'].tolist(),normalized_reference=[1.1]*5)
  refs_three.append(receipt(joint))
  for info,points in loaded:
   hv,igd=score(points,joint);three.append(dict(reference='three_way',**info,hv=hv,igd_plus=igd))
  for pair in PAIR_NAMES:
   subset=[x for x in loaded if x[0]['method'] in pair];ref=reference([x[1] for x in subset],scales);refs_pair[pair].append(receipt(ref))
   for info,points in subset:
    hv,igd=score(points,ref);pairrows[pair].append(dict(reference='pairwise',**info,hv=hv,igd_plus=igd))
 means,macro=reduce_rows(three);tests,wtl=paired_tests(means,'three_way')
 for r in macro:r['reference']='three_way'
 notes=f'当前覆盖 {len(byiid)} IID，{len(complete)} IID×seed 配对组，{len(used)} 个方法运行；过滤 {len(groups)-len(complete)} 个尚未齐全的三方法组。'
 write_report(out/'three_way',three,means,macro,tests,wtl,title,refs_three,notes);table(out/'three_way/behavior.csv',beh)
 # Pair-reference tests share the declared Holm6 family across all three pairs.
 pairtests=[];pairwtl=[];pairreduced={}
 for pair,rows in pairrows.items():
  pm,px=reduce_rows(rows);pairreduced[pair]=(pm,px)
  lookup={(x['iid'],x['method']):x for x in pm};a,b=pair
  for scope in ('all',50,150,250):
   ids=sorted({x['iid'] for x in pm if scope=='all' or x['n']==scope})
   if not ids:continue
   for metric in ('hv','igd_plus'):
    diff=np.asarray([lookup[iid,a][metric]-lookup[iid,b][metric] for iid in ids]);good=diff*(1 if metric=='hv' else -1)
    pairtests.append(dict(reference='pairwise',scope=scope,a=a,b=b,metric=metric,iids=len(ids),raw_p=signedrank(diff),family_size=6))
    pairwtl.append(dict(reference='pairwise',scope=scope,a=a,b=b,metric=metric,iids=len(ids),wins=int((good>TOL).sum()),ties=int((abs(good)<=TOL).sum()),losses=int((good<-TOL).sum())))
 for scope in ('all',50,150,250):holm([x for x in pairtests if x['scope']==scope])
 for pair,name in PAIR_NAMES.items():
  pm,px=pairreduced[pair]
  for r in px:r['reference']='pairwise'
  pthree=[r for r in three if r['method'] in pair];tm,tx=reduce_rows(pthree)
  for r in tm:r['reference']='three_way'
  for r in pm:r['reference']='pairwise'
  for r in tx:r['reference']='three_way'
  tt=[r for r in pairtests+tests if (r['a'],r['b'])==pair];ww=[r for r in pairwtl+wtl if (r['a'],r['b'])==pair]
  po=out/'pairwise'/name
  write_report(po,pairrows[pair]+pthree,pm+tm,px+tx,tt,ww,name,dict(pairwise=refs_pair[pair],three_way=refs_three),notes)
  table(po/'behavior.csv',[r for r in beh if r['method'] in pair])
 dump(out/'AUDIT.json',dict(passed=True,methods=list(METHODS),paired_groups=len(complete),instances=len(byiid),runs=len(used),skipped_partial_groups=len(groups)-len(complete),initials_equal=True,budgets_equal=True,per_seed_scoring=True,holm_family=6,records=receipts))
 return dict(passed=True,paired_groups=len(complete),runs=len(used),report=str(out/'three_way/REPORT.md'))

if __name__=='__main__':
 import argparse,psutil
 p=argparse.ArgumentParser();p.add_argument('records');p.add_argument('output');a=p.parse_args();psutil.Process().cpu_affinity([14,15]);print(aggregate(json.loads(Path(a.records).read_text()),a.output),flush=True)
