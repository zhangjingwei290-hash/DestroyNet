"""Nine five-second technical runs; no formal queue dispatch."""
from pathlib import Path
import json,traceback,time,sys,os
import numpy as np
from runner import R,plan,write,run_case,run_paired,verify_manifest

def four_neighborhood_unit():
 """Real physical evaluator on a four-customer capacity-constrained fixture."""
 from runner import F
 sys.path.insert(0,str(F/'evaluation_source/stage2_repo'));sys.path.insert(0,str(F/'evaluation_source'))
 from solver.data import project_api
 from solver.base_environment import Environment
 from run import load_config
 from audit import physical
 import vnd_runtime
 api=project_api(F/'physical');cfg=load_config(F/'evaluation_source/eval_config.json')
 matrix=(np.ones((5,5))-np.eye(5)).tolist()
 row=dict(kind='instance',instance_id='vnd_four_customer_unit',instance_type='synthetic',split='smoke',n_customers=4,vehicle_capacity=2.,max_delay=0.,depot_time_window=[0.,100.],customer_coords=[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]],customer_demands=[1.]*4,customer_time_windows=[[0.,20.]]*4,customer_service_times=[0.]*4,distance_matrix=matrix,duration_matrix=matrix,original_customer_ids=list(range(5)),source_solution=[[1],[2],[3],[4]])
 inst=api.instance(row);box=dict(offset=[0.]*5,scale=[4.,20.,100.,100.,100.],reference=[1.1]*5)
 env=Environment(api,inst,row,box,(1,2),np.array([1.,0.,0.,0.,0.]),cfg)
 physical(row,dict(routes=env.routes,objectives=env.objectives))
 original=vnd_runtime.moves;order=[];physical_checks=0
 def observed_moves(routes,op,rng):
  order.append(op)
  yield from original(routes,op,rng)
 def checked(row,sol):
  nonlocal physical_checks
  physical(row,sol);physical_checks+=1
 vnd_runtime.moves=observed_moves
 try:result=vnd_runtime.descend(env,row,20261022,time.perf_counter()+2.,checked)
 finally:vnd_runtime.moves=original
 assert result['k']==4 and result['local_optimum']
 assert result['stop_reason']=='four_neighborhood_local_optimum'
 names=list(vnd_runtime.OPS)
 assert order[-4:]==names and all(op=='relocate' for op in order[:-4]),order
 assert all(result['counters'][op]['calls']>0 and result['counters'][op]['attempts']>0 and result['counters'][op]['feasible']>0 and result['counters'][op]['exhausted']==1 for op in names)
 assert result['counters']['relocate']['accepted']>0
 assert all(x['candidate_score']<x['before_score']-1e-9 for x in result['records'] if x['accepted'])
 physical(row,dict(routes=result['routes'],objectives=result['objectives']))
 for e in result['events']:physical(row,e['point'])
 receipt=dict(passed=True,fixture='four customers, capacity2, unit off-diagonal distance/duration, real project physical evaluator',k=result['k'],stop_reason=result['stop_reason'],order=order,calls_by_op={op:result['counters'][op]['calls'] for op in names},accepts_by_op={op:result['counters'][op]['accepted'] for op in names},attempts_by_op={op:result['counters'][op]['attempts'] for op in names},physical_checks=physical_checks,initial_routes=row['source_solution'],final_routes=result['routes'],objectives=result['objectives'],seconds=result['finished']-result['started'])
 write(R/'smoke/four_neighborhood_unit.json',receipt)
 return receipt

def main():
 p=plan();technical=R/p.get('smoke_output','smoke_rerun');records=[];checks=[];write(R/'progress.json',dict(phase='smoke',completed=0,total=9))
 try:
  verify_manifest()
  unit=four_neighborhood_unit()
  for iid in p['smoke_ids']:
   rr=run_paired(iid,p['smoke_seed'],5.,technical/iid)
   records.extend(rr)
   for ref in rr:
    d=json.loads(Path(ref['path']).read_text());item=dict(iid=iid,method=ref['method'],initial_population_count=len(d['initial_population']),physical=True,batches=len(d['batches']),attempts=sum(x['attempts'] for x in d['per_direction']))
    if ref['method']=='vnd':
     names=('relocate','swap','2opt','2opt_star')
     item['calls_by_op']={op:sum(s['calls_by_op'][op] for s in d['vnd_sessions']) for op in names}
     item['accepts_by_op']={op:sum(s['accepts_by_op'][op] for s in d['vnd_sessions']) for op in names}
     item['local_optimum_sessions']=sum(s['local_optimum'] for s in d['vnd_sessions'])
     item['deadline_sessions']=sum(not s['local_optimum'] for s in d['vnd_sessions'])
     item['all_four_neighborhoods_touched']=all(item['calls_by_op'][op]>0 for op in names)
     item['natural_termination_observed']=item['local_optimum_sessions']>0
    checks.append(item)
   write(R/'progress.json',dict(phase='smoke',completed=len(records),total=9,current_iid=iid))
  from reports import aggregate
  aggregate(records,technical/'analysis')
  assert json.loads((technical/'analysis/three_way/AUDIT.json').read_text())['passed']
  vnd=[x for x in checks if x['method']=='vnd']
  passed=unit['passed'] and len(records)==9 and all(x['physical'] for x in checks)
  write(R/'SMOKE.json',dict(passed=passed,technical_runs=len(records),expected_runs=9,formal_started=False,checks=checks,four_neighborhood_unit=unit,dynamic_vnd_coverage_required=False,report=str((technical/'analysis/three_way/REPORT.md').relative_to(R)),scope='5-second technical checks, excluded from formal statistics',failure=None if passed else 'Integration or physical four-neighborhood unit check failed'))
  write(R/'progress.json',dict(phase='smoke_complete' if passed else 'smoke_failed',completed=len(records),total=9,formal_started=False))
  return passed
 except BaseException:
  write(R/'SMOKE.json',dict(passed=False,formal_started=False,checks=checks,technical_runs=len(records),error=traceback.format_exc()))
  raise
if __name__=='__main__':
 if not main():raise SystemExit(2)
