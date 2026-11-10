"""Paired V12/ALNS indicators while the declared VND comparisons are pending."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
 os.environ[_key]='1'
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from reports import F,TOL,behavior,reference,score,reduce_rows,signedrank,holm,write_report,table,dump

PAIR=('ours_v12','alns')

def pair_tests(means):
 tests=[];wtl=[];lookup={(x['iid'],x['method']):x for x in means}
 for scope in ('all',50,150,250):
  ids=sorted({x['iid'] for x in means if scope=='all' or x['n']==scope})
  if not ids:continue
  current=[]
  for metric in ('hv','igd_plus'):
   diff=np.asarray([lookup[iid,PAIR[0]][metric]-lookup[iid,PAIR[1]][metric] for iid in ids])
   row=dict(reference='pairwise',scope=scope,a=PAIR[0],b=PAIR[1],metric=metric,iids=len(ids),raw_p=signedrank(diff),family_size=6,pending_hypotheses=4,provisional=True)
   tests.append(row);current.append(row)
   good=diff*(1 if metric=='hv' else -1)
   wtl.append(dict(reference='pairwise',scope=scope,a=PAIR[0],b=PAIR[1],metric=metric,iids=len(ids),wins=int((good>TOL).sum()),ties=int((np.abs(good)<=TOL).sum()),losses=int((good<-TOL).sum())))
  holm(current+[dict(raw_p=1.) for _ in range(4)])
 return tests,wtl

def aggregate_pair(records,out):
 out=Path(out)/'ours_vs_alns';groups=defaultdict(dict);seen=set()
 for original in records:
  r=dict(original)
  if r['method'] not in PAIR:continue
  key=(r['iid'],int(r['seed']),r['method']);assert key not in seen,'Duplicate method/IID/seed'
  seen.add(key);groups[key[:2]][r['method']]=r
 complete={key:group for key,group in groups.items() if set(group)==set(PAIR)}
 if not complete:raise ValueError('No complete V12/ALNS IID/seed pair')
 byiid=defaultdict(list)
 for (iid,_),group in complete.items():byiid[iid].extend(group.values())
 boxes=json.loads((F/'evaluation_source/boxes.json').read_text()) if F.exists() else {}
 rows=[];beh=[];refs=[];receipts=[];seed_coverage={}
 for iid,group in sorted(byiid.items()):
  loaded=[];initials={};budgets={};seeds=set()
  for r in group:
   d=json.loads(Path(r['path']).read_text(encoding='utf8'));seed=int(r['seed']);method=r['method']
   assert d['physical_audit_passed'] and d['iid']==iid and int(d['seed'])==seed and d['method']==method
   if seed in initials:assert initials[seed]==d['initial_population'],'Common initial population differs'
   else:initials[seed]=d['initial_population']
   if seed in budgets:assert budgets[seed]==d['budget_seconds'],'Paired budgets differ'
   else:budgets[seed]=d['budget_seconds']
   info=dict(iid=iid,n=int(r.get('n',iid.split('-')[0])),seed=seed,method=method,budget=d['budget_seconds'],seconds=d['online_seconds'],**behavior(d))
   points=np.asarray([p['objectives'] for p in d['archive']],dtype=float)
   assert len(points)>0 and np.isfinite(points).all()
   loaded.append((info,points));beh.append(info.copy());seeds.add(seed)
   receipts.append(dict(iid=iid,seed=seed,method=method,path=str(r['path']),archive_points=len(points)))
   del d
  seed_coverage[iid]=sorted(seeds)
  ref=reference([points for _,points in loaded],boxes[iid]['scale'] if iid in boxes else np.ones(5))
  refs.append(dict(iid=iid,methods=list(PAIR),seeds=sorted(seeds),ideal=ref['ideal'].tolist(),span=ref['span'].tolist(),zero_coordinates=np.flatnonzero(ref['zero']).tolist(),reference_pf=ref['pf'].tolist(),normalized_reference=[1.1]*5))
  for info,points in loaded:
   hv,igd=score(points,ref);rows.append(dict(reference='pairwise',**info,hv=hv,igd_plus=igd))
 means,macro=reduce_rows(rows)
 for row in macro:row['reference']='pairwise'
 for row in means:row['reference']='pairwise'
 tests,wtl=pair_tests(means)
 notes=(f'阶段配对报告：{len(byiid)} IID，{len(complete)} 个完整 IID×seed 配对组，共 {2*len(complete)} 次搜索。'
        f'尚未成对的 {len(groups)-len(complete)} 个 IID×seed 组未进入指标与检验。'
        '参考集仅包含本次两方法已完成配对种子的独立档案；VND结果尚未纳入，三方共同参考指标待三方齐全后生成。'
        '按预声明的每scope Holm6家族保留另外四项VND相关假设，当前以p=1占位。holm_p是保守阶段值，最终三组两两检验齐全后按同一家族重算；不能当作已经完成全部六项检验。'
        '每个IID采用其实际完整配对seed集合，完整20seed覆盖见seed_coverage.json。')
 write_report(out,rows,means,macro,tests,wtl,'V12 Cycle 4 vs ALNS — paired interim',refs,notes)
 table(out/'behavior.csv',beh);dump(out/'seed_coverage.json',seed_coverage)
 audit=dict(passed=True,stage='paired_interim',methods=list(PAIR),runs=2*len(complete),paired_groups=len(complete),instances=len(byiid),skipped_partial_groups=len(groups)-len(complete),initials_equal=True,budgets_equal=True,physical_flags_verified=True,per_seed_scoring=True,iid_weighted_macro=True,holm_family=6,pending_hypotheses=4,pending_hypothesis_p=1.,holm_provisional=True,independent_pair_reference=True,three_way_reference_available=False,seed_coverage=seed_coverage,records=receipts)
 dump(out/'AUDIT.json',audit)
 return dict(passed=True,paired_groups=len(complete),runs=2*len(complete),report=str(out/'REPORT.md'))

if __name__=='__main__':
 import argparse,psutil
 p=argparse.ArgumentParser();p.add_argument('records');p.add_argument('output');a=p.parse_args()
 psutil.Process().cpu_affinity([14,15])
 print(json.dumps(aggregate_pair(json.loads(Path(a.records).read_text(encoding='utf8')),a.output),ensure_ascii=False),flush=True)
