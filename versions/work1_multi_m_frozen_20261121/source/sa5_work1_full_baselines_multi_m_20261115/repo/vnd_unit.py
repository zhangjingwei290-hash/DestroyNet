import sys,time
import numpy as np

def four_neighborhood_unit():
 """Real physical evaluator on a four-customer capacity-constrained fixture."""
 from settings import F, SOURCE
 sys.path.insert(0,str(F/'evaluation_source/stage2_repo'));sys.path.insert(0,str(F/'evaluation_source'))
 from solver.data import project_api
 from lean_worker import PhysicalEnvironment
 from run import load_config
 from evaluate_case import physical
 import vnd_runtime
 api=project_api(F/'physical');cfg=load_config(F/'evaluation_source/eval_config.json')
 matrix=(np.ones((5,5))-np.eye(5)).tolist()
 row=dict(kind='instance',instance_id='vnd_four_customer_unit',instance_type='synthetic',split='smoke',n_customers=4,vehicle_capacity=2.,max_delay=0.,depot_time_window=[0.,100.],customer_coords=[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]],customer_demands=[1.]*4,customer_time_windows=[[0.,20.]]*4,customer_service_times=[0.]*4,distance_matrix=matrix,duration_matrix=matrix,original_customer_ids=list(range(5)),source_solution=[[1],[2],[3],[4]])
 inst=api.instance(row);box=dict(offset=[0.]*5,scale=[4.,20.,100.,100.,100.],reference=[1.1]*5)
 from types import SimpleNamespace
 pool = SimpleNamespace(api=api, load=lambda iid: (inst,row,box,(1,2)))
 env=PhysicalEnvironment(pool,row['instance_id'],cfg,np.array([1.,0.,0.,0.,0.]))
 env.active_objectives=(0,1)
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

 return receipt

