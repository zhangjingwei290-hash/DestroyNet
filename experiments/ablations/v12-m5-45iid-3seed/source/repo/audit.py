"""Independent result-boundary feasibility and acceptance audit."""
from pathlib import Path
import json,math
from variants import METHODS
F=Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')

def physical(row,sol):
 routes=sol['routes'];n=row['n_customers']
 assert sorted(c for r in routes for c in r)==list(range(1,n+1)) and all(routes)
 f=[len(routes),0.,0.,0.,0.]
 for route in routes:
  assert sum(row['customer_demands'][c-1] for c in route)<=row['vehicle_capacity']+1e-8
  t=0.;p=0
  for c in route:
   t+=row['duration_matrix'][p][c];f[1]+=row['distance_matrix'][p][c]
   lo,hi=row['customer_time_windows'][c-1]
   assert t<=hi+row['max_delay']+1e-6
   f[3]+=max(0,lo-t);f[4]+=max(0,t-hi);t=max(t,lo)+row['customer_service_times'][c-1];p=c
  t+=row['duration_matrix'][p][0];f[1]+=row['distance_matrix'][p][0]
  assert t<=row['depot_time_window'][1]+1e-6
  f[2]=max(f[2],t)
 assert all(abs(a-b)<=1e-6 for a,b in zip(f,sol['objectives']))

def audit_result(path,iid=None,seed=None,budget=None,method=None):
 path=Path(path);d=json.loads(path.read_text(encoding='utf8'))
 if iid is not None:assert d['iid']==iid
 if seed is not None:assert d['seed']==seed
 if budget is not None:assert d['budget_seconds']==budget
 if method is not None:assert d['method']==method
 assert d['method'] in METHODS
 assert d['physical_audit_passed'] and d['workers']==16 and len(d['initial_population'])==16
 row=json.loads((F/f"data/test/{d['iid']}.json").read_text())
 for field in ('initial_population','initial_archive','archive','population'):
  for sol in d[field]:physical(row,sol)
 for e in d['point_events']:assert 0<=e['seconds']<=d['budget_seconds']
 skipped={}
 for x in d['records']:
  key=x['batch'],x['direction']
  if x.get('late',False):
   skipped[key]=skipped.get(key,0)+1
  if x.get('candidate_objectives') is not None:
   assert not x.get('late',False) and x['completed_seconds'] is not None and 0<=x['completed_seconds']<=d['budget_seconds']
  if d['method']=='vnd':
   if x['accepted']:assert x['candidate_score']<x['before_score']-1e-9
   assert not x.get('worse_accepted',False)
  elif not x.get('late',False) and x.get('candidate_score') is not None:
   temp=x['temperature'];delta=x['candidate_score']-x['before_score'];p=1. if delta<=0 else math.exp(-delta/temp)
   if abs(p-x['probability'])>=1e-10 and skipped.get(key,0):
    # Timed-out repair waves are logged but do not advance the SA transition.
    temp*=.01**(-skipped[key]/6)
    p=1. if delta<=0 else math.exp(-delta/temp)
   assert abs(p-x['probability'])<1e-10,(path,key,x['step'],p,x['probability'])
   assert x['accepted']==(x['uniform']<p)
 for session in d.get('vnd_sessions',[]):
  assert session['k']<=4
  assert session['local_optimum']==(session['k']>=4)
  assert session['stop_reason'] in ('four_neighborhood_local_optimum','deadline')
  assert not session['local_optimum'] or session['stop_reason']=='four_neighborhood_local_optimum'
 return d
