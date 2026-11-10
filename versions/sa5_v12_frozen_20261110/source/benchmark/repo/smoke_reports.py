"""Synthetic indicator/statistics checks; no optimization search."""
from pathlib import Path
import os,itertools,json
import numpy as np,psutil
os.environ['CUDA_VISIBLE_DEVICES']=''
from reports import aggregate,signedrank,METHODS,dump

def main():
 psutil.Process().cpu_affinity([14,15]);root=Path(__file__).resolve().parents[1]/'smoke/report_fixture';root.mkdir(parents=True,exist_ok=True)
 # Every sign arrangement under the null is compared with the exact DP, including ties/zeros.
 cases=[[1,2,3],[-1,1,2,2,0],[-1,-2,1,3,0],[0,0,0],[1,-1]]
 from scipy.stats import rankdata
 for diff in cases:
  d=np.asarray(diff,float);d=d[abs(d)>1e-12]
  if not len(d):expected=1.
  else:
   ranks=rankdata(abs(d));center=ranks.sum()/2;observed=ranks[d>0].sum()
   expected=sum(abs(np.dot(sign,ranks)-center)>=abs(observed-center)-1e-12 for sign in itertools.product((0,1),repeat=len(d)))/2**len(d)
  assert abs(signedrank(diff)-expected)<1e-14,(diff,signedrank(diff),expected)
 assert abs(signedrank([1]*45)-2**-44)<1e-20
 records=[]
 for n in [50,150,250]:
  for seed in [20261022,20261023]:
   for j,method in enumerate(METHODS):
    points=[[10+j,100-j*2,100+j,10+(seed%2),5-j],[12-j,95+j,110-j,12,3+j]]
    raw=dict(method=method,physical_audit_passed=True,initial_population=[dict(routes=[[1]],objectives=[1,2,3,4,5])],budget_seconds=5,online_seconds=5,batches=[{}]*3,archive=[dict(objectives=p,routes=[[1]]) for p in points],records=[],per_direction=[dict(attempts=10,accepted=3,improvements=2)],vnd_sessions=[])
    path=root/f'{n}_{seed}_{method}.json';dump(path,raw);records.append(dict(iid=f'{n}-0-0',n=n,seed=seed,method=method,path=str(path)))
 result=aggregate(records,root/'analysis',title='Synthetic report contract smoke')
 assert result['runs']==18
 for name in ['ours_vs_alns','ours_vs_vnd','alns_vs_vnd']:
  p=root/'analysis/pairwise'/name
  assert json.loads((p/'AUDIT.json').read_text())['passed']
  refs=json.loads((p/'references.json').read_text());assert len(refs['pairwise'])==3
 import csv
 rows=list(csv.DictReader((root/'analysis/three_way/tests.csv').open(encoding='utf-8-sig')))
 assert len(rows)==24 and all(0<=float(r['raw_p'])<=float(r['holm_p'])<=1 for r in rows)
 means=list(csv.DictReader((root/'analysis/three_way/per_instance.csv').open(encoding='utf-8-sig')))
 assert all(r['seeds']=='2' and r['hv_sd']!='' for r in means)
 summary=dict(passed=True,exact_signedrank_matches_enumeration=True,fortyfive_tie_case_exact=True,three_way_and_three_pairs=True,reference_scopes_separate=True,sample_sd=True,runs=18)
 dump(root/'SMOKE_REPORTS.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
