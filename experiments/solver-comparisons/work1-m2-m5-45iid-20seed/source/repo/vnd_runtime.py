"""Full first-improvement VND; only local and instance deadlines truncate scans."""
import copy,time,os
import numpy as np
from vnd_moves import moves
OPS=('relocate','swap','2opt','2opt_star')
POOL=None
CFG=None
ENVS={}

def warm(iid):
 global POOL,CFG
 if POOL is None:
  from evaluate_case import Pool,F
  from run import load_config
  CFG=load_config(F/'evaluation_source/eval_config.json');CFG.project_root=str(F/'physical');CFG.step5_reference_penalty=1.
  POOL=Pool(CFG)
 POOL.load(iid)
 if iid not in ENVS:
  from lean_worker import PhysicalEnvironment as Environment
  ENVS[iid]=Environment(POOL,iid,CFG,np.ones(5)/5)

def vnd_job(t):
 from lean_worker import PhysicalEnvironment as Environment
 from evaluate_case import physical
 warm(t['iid']);env=ENVS[t['iid']];env.routes=copy.deepcopy(t['routes']);env.objectives=np.asarray(t['objectives']);env.preference=np.asarray(t['weight']);env.archive=[dict(routes=copy.deepcopy(env.routes),objectives=env.objectives.tolist())]
 env.dynamic_ideal=np.asarray(t['ideal']);env.dynamic_span=np.asarray(t['span']);env.active_objectives=t['active']
 return descend(env,t['row'],t['seed'],t['deadline'],physical)

def descend(env,row,seed,deadline,physical):
 from objective_space import union
 rng=np.random.default_rng(seed);k=0;records=[];events=[];started=time.perf_counter()
 counters={op:dict(calls=0,attempts=0,feasible=0,infeasible=0,accepted=0,exhausted=0,late=0) for op in OPS}
 while k<4 and time.perf_counter()<deadline:
  op=OPS[k];c=counters[op];c['calls']+=1;changed=False;exhausted=True
  before=env.score(env.objectives)
  for trial,q in moves(env.routes,op,rng):
   if time.perf_counter()>=deadline:exhausted=False;break
   c['attempts']+=1
   if not env.api.feasible(env.solution(trial),env.instance):c['infeasible']+=1;continue
   candidate=env.evaluate(trial);physical(row,dict(routes=trial,objectives=candidate));checked=time.perf_counter()
   if checked>=deadline:c['late']+=1;exhausted=False;break
   c['feasible']+=1;score=env.score(candidate);accepted=score<before-1e-9
   point=dict(routes=copy.deepcopy(trial),objectives=candidate.tolist());active=list(env.active_objectives)
   novel=not any(np.all(np.asarray(p['objectives'])[active]<=candidate[active]) for p in env.archive)
   if novel:env.archive=union(env.archive,[point],env.active_objectives);events.append(dict(perf=checked,point=point))
   if accepted or novel:records.append(dict(op=op,q=q,accepted=bool(accepted),before_score=before,candidate_score=score,checked=checked,candidate_objectives=candidate.tolist()))
   if accepted:
    env.routes=trial;env.objectives=candidate;c['accepted']+=1;changed=True;break
  if changed:k=0
  elif exhausted:c['exhausted']+=1;k+=1
  else:break
 return dict(routes=env.routes,objectives=env.objectives.tolist(),events=events,records=records,counters=counters,k=k,local_optimum=k>=4,stop_reason='four_neighborhood_local_optimum' if k>=4 else 'deadline',started=started,finished=time.perf_counter(),pid=os.getpid())

def collect_vnd(ex,lanes,iid,budget,deadline,timer,row,archive,records,stats,physical):
 from objective_space import union
 start=time.perf_counter();local_deadline=min(deadline,start+min(10.,budget/16.,max(0.,deadline-start)))
 tasks=[dict(iid=iid,weight=v['s'].env.preference.tolist(),active=v['s'].env.active_objectives,routes=v['s'].env.routes,objectives=v['s'].env.objectives.tolist(),ideal=v['s'].env.dynamic_ideal.tolist(),span=v['s'].env.dynamic_span.tolist(),row=row,seed=int(v['s'].rng.integers(0,2**31-1)),deadline=local_deadline) for v in lanes]
 fs=[ex.submit(vnd_job,t) for t in tasks];results=[f.result(timeout=40) for f in fs];receipts=[]
 for v,r in zip(lanes,results):
  k=v['k'];v['vnd_complete']=r['local_optimum'];v['step']=sum(c['calls'] for c in r['counters'].values())
  v['best_routes']=r['routes'];v['best_obj']=np.asarray(r['objectives']);v['bestscore']=v['s'].env.score(v['best_obj'])
  for e in r['events']:
   assert e['perf']<=local_deadline and e['perf']<=deadline
   archive[:]=union(archive,[e['point']],v['s'].env.active_objectives)
  stats[k]['attempts']+=sum(c['attempts'] for c in r['counters'].values());stats[k]['accepted']+=sum(c['accepted'] for c in r['counters'].values());stats[k]['improvements']=stats[k]['accepted']
  for x in r['records']:
   records.append(dict(direction=k,step=v['step'],q=x['q'],repair='vnd_'+x['op'],accepted=x['accepted'],improved_best=x['accepted'],worse_accepted=False,late=False,completed_seconds=x['checked']-timer,candidate_objectives=x['candidate_objectives'],before_score=x['before_score'],candidate_score=x['candidate_score'],temperature=None))
  receipts.append(dict(direction=k,steps=v['step'],calls_by_op={op:c['calls'] for op,c in r['counters'].items()},accepts_by_op={op:c['accepted'] for op,c in r['counters'].items()},counters=r['counters'],k=r['k'],stop_reason=r['stop_reason'],local_optimum=r['local_optimum'],deadline_seconds=local_deadline-timer))
 return receipts
