"""Shared MOEA/D host: V12 seven-step SA, ALNS seven-step SA, and timed full VND."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import sys,json,time,copy,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np,psutil
from settings import F, SOURCE, dump
sys.path.extend((str(SOURCE / 'stage2_repo'), str(SOURCE)))
O = Path(os.environ['CASE_ROOT'])
O.mkdir(parents=True, exist_ok=True)

class Pool:
 def __init__(self,cfg):
  from solver.data import project_api
  self.api=project_api(F/'physical');self.cache={};self.split=os.environ.get('DATA_SPLIT','fit' if os.environ.get('TRAIN_CAPTURE') else 'test');self.boxes=json.loads((F/'data/FIT_MANIFEST.json').read_text())['boxes'] if self.split=='fit' else json.loads((F/'evaluation_source/boxes.json').read_text())
 def load(self,iid):
  from solver.config import q_values
  if iid not in self.cache:
   row=json.loads((F/f'data/{self.split}/{iid}.json').read_text());inst=self.api.instance(row)
   if iid not in self.boxes:
    from data_contract import physical_box
    self.boxes[iid]=physical_box(inst)
   self.cache[iid]=(inst,row,self.boxes[iid],q_values(row['n_customers']))
  return self.cache[iid]

WORK=None

def write(name,d):
 dump(O/name,d)
def worker_init(q,barrier):
 global WORK
 affinity=q.get();psutil.Process().cpu_affinity(affinity)
 from solver.data import project_api
 WORK=(project_api(F/'physical'),{},barrier)
 write(f'worker_{os.getpid()}.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),ppid=os.getppid(),cmd=psutil.Process().cmdline(),affinity=affinity))
def ready(_):
 WORK[2].wait(timeout=60);return os.getpid()
def repair_job(t):
 api,cache,barrier=WORK
 if t['iid'] not in cache:cache[t['iid']]=api.instance(json.loads((F/f"data/{os.environ['DATA_SPLIT']}/{t['iid']}.json").read_text()))
 from solver.repair import repair
 started=time.perf_counter();r=repair(cache[t['iid']],t['routes'],t['removed'],t['repair'],t['weight'],t['scalar_context'],t['seed'],t['deadline']);finished=time.perf_counter()
 return dict(result=r,direction=t['k'],pid=os.getpid(),started=started,finished=finished)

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

def warm_worker(iid):
 api,cache,barrier=WORK
 cache[iid]=api.instance(json.loads((F/f"data/{os.environ.get('DATA_SPLIT','fit' if os.environ.get('TRAIN_CAPTURE') else 'test')}/{iid}.json").read_text()))
 from solver.repair import repair
 if 'vnd' in json.loads(os.environ['METHODS']):
  from vnd_runtime import warm
  warm(iid)
 write(f'worker_{os.getpid()}.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),ppid=os.getppid(),cmd=psutil.Process().cmdline(),affinity=psutil.Process().cpu_affinity(),torch_loaded='torch' in sys.modules,rss=psutil.Process().memory_info().rss))
 barrier.wait(timeout=90)
 return os.getpid()

def main():
 import torch
 from run import load_config
 from network import ObjectiveSetController, policy_input
 from expert_features import FrozenExperts
 from dr_alns import DRALNSController, REPAIR_NAMES, UniformExpertController
 from nsga3 import NSGA3Search
 from session_contract import calibrated_temperature,Session
 from opportunity import OpportunityEMA
 from solver.config import REPAIRERS
 from solver.environment import Environment,Adaptive,LocalSession
 from solver.outer import Genome
 from dra import MultiObjectiveSearch
 from objective_space import dynamic_coordinates,dynamic_score,union
 from stage2_structured import route_context
 psutil.Process().cpu_affinity(json.loads(os.environ.get('PARENT_AFFINITY','[6,7]')));torch.set_num_threads(1);torch.set_num_interop_threads(1);assert torch.cuda.is_available();cfg=load_config(F/'evaluation_source/eval_config.json');cfg.project_root=str(F/'physical');cfg.cpu_workers=0;cfg.step5_reference_penalty=1.;pool=Pool(cfg)
 BUDGET = float(os.environ['CASE_SECONDS'])
 CAP = 7
 SEED = int(os.environ['CASE_SEED'])
 IID = os.environ['CASE_IID']
 active_objectives = tuple(json.loads(os.environ['ACTIVE_OBJECTIVES']))
 collecting = os.environ.get('SESSION_ROLLOUT') == '1'
 methods = json.loads(os.environ['METHODS'])
 from solver.environment import classical_removal, classical_removal_exact_q
 from settings import GOALS
 objectives = tuple(GOALS.values()) if collecting else (active_objectives,)
 from types import SimpleNamespace
 from stage2_session import raw_context
 budget = BUDGET
 expert_methods = {'ours','single_dpr'}.intersection(methods)
 if 'ours' in methods:
  actor = ObjectiveSetController().cuda()
  actor.load_state_dict(torch.load(os.environ['GATE_PATH'], map_location='cuda', weights_only=True))
  actor.eval()
 if 'single_dpr' in methods:
  uniform_actor = UniformExpertController().cuda().eval()
 if 'dr_alns' in methods:
  dr_actor = DRALNSController().cuda()
  dr_actor.load_state_dict(torch.load(os.environ['GATE_PATH'], map_location='cuda', weights_only=True))
  dr_actor.eval()
 if expert_methods:
  experts = FrozenExperts(cfg)
 ctx=mp.get_context('spawn');q=ctx.Queue()
 worker_cpus=json.loads(os.environ.get('WORKER_CPUS','[8,9,10,11,12,13]'))
 for k in range(16):q.put([worker_cpus[k%len(worker_cpus)]])
 barrier=ctx.Barrier(16);ex=ProcessPoolExecutor(16,mp_context=ctx,initializer=worker_init,initargs=(q,barrier));reports=[]
 try:
  fs=[ex.submit(ready,k) for k in range(16)];pids=[f.result(timeout=120) for f in fs];assert len(set(pids))==16
  inst,row,box,_=pool.load(IID)
  fs=[ex.submit(warm_worker,IID) for _ in range(16)];assert len(set(f.result(timeout=120) for f in fs))==16
  if expert_methods or 'dr_alns' in methods:
   warm_env = Environment(pool,IID,cfg,np.ones(5)/5)
   warm_session = LocalSession(warm_env, Adaptive(len(warm_env.q_values)),SEED,30.,30.,30.)
   obs = warm_session.prepare()
   phys = obs['x'][1:,[18,17,19,12,13]].numpy()
   route = route_context(inst,warm_env.routes,phys)
   warm_row = policy_input(warm_env,phys,route,[1,1,0,0,0,0,1],warm_env.archive,0,0.,scalar_only=not expert_methods)
   if expert_methods:
    experts.fill([obs],[warm_row],[warm_env.preference],[[0.,0.]])
    for policy in ([actor] if 'ours' in methods else []) + ([uniform_actor] if 'single_dpr' in methods else []):
     with torch.no_grad():
      policy.parameters_for([warm_row])
   if 'dr_alns' in methods:
    with torch.no_grad():
     dr_actor.distributions([warm_row])
   torch.cuda.synchronize()
  write('READY.json', dict(worker_count=len(pids), workers=pids))
  initial_reference=None
  for method in methods:
   neural = method in expert_methods
   dr = method == 'dr_alns'
   nsga = method == 'nsga3_alns'
   classic = method in ('alns', 'nsga3_alns')
   search_type = NSGA3Search if nsga else MultiObjectiveSearch
   timer=time.perf_counter();sampling_deadline=timer+BUDGET
   deadline=float("inf") if collecting else sampling_deadline
   states=[]
   for mask in objectives:
    search=search_type(pool,IID,cfg,SEED,mask,heuristic=classic)
    alg=search.algorithm
    initial=[dict(routes=copy.deepcopy(p.X[0].routes),objectives=p.F.tolist()) for p in alg.pop]
    for point in initial:
     physical(row,point)
    n=len(search.ref_dirs)
    states.append(SimpleNamespace(search=search,initial=initial,initial_archive=copy.deepcopy(search.archive),
                  archive=search.archive,stall=[0]*n,historical=[None]*n,last_repair=[0.]*n,
                  rate=OpportunityEMA(),generation=0,
                  stats=[dict(calls=0,completed_sessions=0,attempts=0,accepted=0,improvements=0,
                              worse=0,late=0) for _ in range(n)]))
   if not collecting:
    if initial_reference is None:initial_reference=states[0].initial
    else:assert initial_reference==states[0].initial,'Common initial population differs'
   initial_seconds=time.perf_counter()-timer
   point_events=[dict(seconds=initial_seconds,objectives=p['objectives']) for p in states[0].archive] if not collecting else []
   records=[];batches=[];training_rows=[];session_rows=[];all_vnd_sessions=[]
   last_log=0.;physical_count=sum(len(x.initial) for x in states)
   print(method,'START',json.dumps({'pid':os.getpid(),'initial_seconds':initial_seconds}),flush=True)
   required_coverage={(m,stage) for m in GOALS for stage in range(3)} if collecting else set()
   covered=set()
   while True:
    batch_start=time.perf_counter()
    supplemental=collecting and batch_start>=sampling_deadline
    if supplemental:
     missing=required_coverage-covered
     if not missing:break
     m,batch_stage=min(missing,key=lambda pair:(pair[1],pair[0]))
     slot=next(x for x in states if len(x.search.active)==m)
    elif batch_start>=deadline:
     break
    else:
     slot=states[len(batches)%len(states)]
     batch_stage=min(2,int(3*(batch_start-timer)/budget)) if collecting else None
    search=slot.search
    alg=search.algorithm
    active_objectives=search.active
    direction_count=len(search.ref_dirs)
    archive=slot.archive
    new_points=[]
    stall,historical,last_repair,rate,stats=slot.stall,slot.historical,slot.last_repair,slot.rate,slot.stats
    source=alg.pop.copy()
    if nsga:
     ref=search.base.offset+search.base.scales*np.asarray(search.base.box['reference'])
     ideal,span=dynamic_coordinates([p['objectives'] for p in archive],search.base.scales,ref,active_objectives)
    # Share the route crossover and feasibility fallback across search families.
    def vary():
     children=[]
     if nsga:
      pairs=iter(search.parent_pairs(source,ideal,span,16))
      available=np.ones(direction_count,dtype=bool)
      order=[]
     else:
      order=search.selected()
     for k in (range(16) if nsga else order):
      if time.perf_counter()>=deadline:break
      parents=(source[np.asarray([next(pairs)])] if nsga else alg.selection.do(
          alg.problem,source,1,alg.mating.crossover.n_parents,neighbors=[alg.neighbors[k]]))
      off=np.random.choice(alg.mating.do(alg.problem,source,1,parents=parents,n_max_iterations=1));g=off.X[0];routes=g.routes
      if not pool.api.feasible(search.base.solution(routes),search.base.instance):routes=g.fallback
      off.set('X',np.asarray([Genome(copy.deepcopy(routes),copy.deepcopy(routes))],dtype=object));off.set('F',search.base.evaluate(routes))
      if nsga:
       _,distances=search.associate(off.F[None],ideal,span)
       k=int(np.argmin(np.where(available,distances[0],np.inf)))
       available[k]=False
       order.append(k)
      children.append((int(k),off))
     return order,children
    order,children=search._random_call(vary)
    if not children or time.perf_counter()>=deadline:break
    if not nsga:
     ref=search.base.offset+search.base.scales*np.asarray(search.base.box['reference']);ideal,span=dynamic_coordinates([p['objectives'] for p in archive],search.base.scales,ref,active_objectives)
    score=lambda values,weight:dynamic_score(values,weight,ideal,span,ref,search.base.scales,1.,1e-3,active_objectives)
    v_rate=0. if dr else rate.value(score);local_started=time.perf_counter();row_start=len(training_rows);record_start=len(records);lanes=[]
    for k,off in children:
     if time.perf_counter()>=deadline:break
     env=Environment(pool,IID,cfg,search.ref_dirs[k],routes=off.X[0].routes,active_objectives=active_objectives);env.dynamic_ideal=ideal.copy();env.dynamic_span=span.copy()
     now=time.perf_counter()
     if now>=deadline:break
     physical(row,dict(routes=env.routes,objectives=env.objectives));physical_count+=1
     if time.perf_counter()>=deadline:break
     admitted=time.perf_counter()
     archive=union(archive,env.archive,active_objectives)
     point_events.append(dict(seconds=admitted-timer,objectives=env.objectives.tolist()))
     if collecting:
      new_points.append(dict(routes=env.routes,objectives=env.objectives.tolist()))
     lane_started=time.perf_counter()
     remaining=max(0.,sampling_deadline-lane_started)
     local_budget=budget if collecting else max(1e-9,remaining)
     s=LocalSession(env,search.adaptive[k],int(SEED+1009*(len(batches)*direction_count+k)),budget,remaining,local_budget)
     s.budget=local_budget;s.outer_deadline=deadline;s.solver_task_deadline=deadline
     v_deadline=lane_started+remaining
     s.repair_seconds_since_refresh=0.;s.last_gnn_refresh_seconds=0.;s.dirty_since_refresh=False;s.adaptive.best=env.score(env.objectives)
     lanes.append(dict(k=k,s=s,off=off,virtual_deadline=v_deadline,lane_started=lane_started,step=0,previous_hidden=None,bestscore=env.score(env.objectives),best_routes=copy.deepcopy(env.routes),best_obj=env.objectives.copy(),temperature0=calibrated_temperature(.01,.5),rng=np.random.default_rng(np.random.SeedSequence([SEED,len(batches),k,719])),physical=None,rc=None))
     lanes[-1]['transition']=Session(env.score(env.objectives),env.score(env.objectives),calibrated_temperature(.01,.5),calibrated_temperature(.0001,.5))
     lanes[-1]['historical_start']=None if historical[k] is None else env.score(historical[k])
     stats[k]['calls']+=1
    if not lanes:break
    vnd_sessions=[]
    if method=='vnd':
     from vnd_runtime import collect_vnd
     vnd_sessions=collect_vnd(ex,lanes,IID,BUDGET,deadline,timer,row,archive,records,stats,physical)
     point_events.extend(dict(seconds=x['completed_seconds'],objectives=x['candidate_objectives']) for x in records[record_start:])
    waves=0
    for j in range(CAP if method!="vnd" else 0):
     action_wave_started=time.perf_counter()
     if time.perf_counter()>=deadline:break
     active=[];policy_rows=[];observations=[];preferences=[];dynamics=[]
     for v in lanes:
      s=v['s'];env=s.env
      s.elapsed=max(0.,time.perf_counter()-v['lane_started']) if collecting else max(0.,s.global_start-(v['virtual_deadline']-time.perf_counter()))
      if v['transition'].closed or (not collecting and s.remaining()<=0):
       continue
      observation=s.prepare(include_observation=neural or dr)
      if neural or dr:
       physical_features_now=observation['x'][1:,[18,17,19,12,13]].numpy()
       route=route_context(env.instance,env.routes,physical_features_now)
       elapsed=time.perf_counter()-timer
       state=v['transition'].state(max(0.,1-elapsed/budget))
       policy_rows.append(policy_input(env,physical_features_now,route,state,archive,
                                       stall[v['k']],last_repair[v['k']],scalar_only=dr))
       policy_rows[-1]['elapsed']=elapsed
       if neural:
        # The pretrained q head uses the same predecision context as V12.
        observation['context']=torch.from_numpy(raw_context(s))
        observations.append(observation)
        preferences.append(env.preference)
        ids=list(active_objectives)
        z=(env.objectives[ids]-ideal[ids])/span[ids]
        dynamics.append([z.mean(),(env.preference[ids]*z).max()])
       else:
        del policy_rows[-1]['physical'],policy_rows[-1]['route']
      active.append(v)
     if not active:
      break
     if neural:
      next_hidden=experts.fill(observations,policy_rows,preferences,dynamics)
      policy=actor if method=='ours' else uniform_actor
      actions=policy.sample(policy_rows,[v['s'].cache_rng for v in active],
                                       [v['s'].env.neighbors for v in active],record=collecting)
     elif dr:
      actions=dr_actor.sample(policy_rows,[v['s'].cache_rng for v in active],record=collecting)
     tasks=[];used=[]
     for index,v in enumerate(active):
      s=v['s'];env=s.env;k=v['k']
      if time.perf_counter()>=deadline:
       s.pending=None
       continue
      if neural:
       action=actions[index]
       v['cache_hidden']=next_hidden[index:index+1].clone()
       removed=env.deletion(action)
       from action_rules import select_coupled_repair
       repair_names=('greedy','noisy_greedy','regret2','regret3')
       repair_weights=[s.adaptive.selector.repair_weights[REPAIRERS.index(name)] for name in repair_names]
       choice=select_coupled_repair(len(removed),env.instance.n_customers,action['mode'],j,s.pending[1],repair_weights,s.rng)
       repair_idx=REPAIRERS.index(repair_names[choice])
       s.pending=(s.pending[0],repair_idx)
      elif dr:
       action=actions[index]
       removed=classical_removal_exact_q(env,action['kind'],action['q'],s.rng)
       action['removed']=removed
       s.pending=(s.pending[0],REPAIRERS.index(REPAIR_NAMES[action['repair']]))
      else:
       removed=classical_removal(env,s.pending[0],s.rng);action=dict(q=len(removed),removed=removed)
      if collecting:
        replay=policy_rows[index]
        elapsed=replay.pop('elapsed')
        replay.update(expert=k,batch=len(batches),local_step=j,stage=batch_stage,supplemental=supplemental,
                      elapsed_seconds=elapsed, m=len(active_objectives),
                      cross_stall=stall[k])
        v['pending_replay']=replay
      assert len(set(removed))==len(removed) and 1<=len(removed)<=env.instance.n_customers
      v['action']=action;v['before_routes']=copy.deepcopy(env.routes);v['before_obj']=env.objectives.copy();v['before_score']=env.score(env.objectives);v['before_best']=v['bestscore'];v['before_stagnation']=env.stagnation
      if v['step']==0:v['historical_before']=None if historical[k] is None else env.score(historical[k]);v['historical_start']=v['historical_before']
      if time.perf_counter()>=deadline:s.pending=None;continue
      repairer=REPAIRERS[s.pending[1]];task=dict(iid=IID,k=k,destroy_index=int(s.pending[0]),repair_index=int(s.pending[1]),routes=copy.deepcopy(env.routes),removed=list(removed),repair=repairer,weight=env.preference.copy(),scalar_context=env.scalar_context(),seed=int(s.rng.integers(0,2**31-1)),deadline=min(deadline,time.perf_counter()+cfg.repair_seconds));tasks.append(task);used.append(v)
     if not tasks:break
     wave_started=time.perf_counter();fs=[ex.submit(repair_job,t) for t in tasks];returned=[f.result(timeout=40) for f in fs];waves+=1;wave_seconds=time.perf_counter()-action_wave_started
     from opportunity import attributed_seconds
     costs=attributed_seconds(wave_seconds,[res["finished"]-res["started"] for res in returned])
     for v,task,res,own_wave_seconds in zip(used,tasks,returned,costs):
      k=v['k'];s=v['s'];env=s.env;r=res['result'];stats[k]['attempts']+=1;v['step']+=1;last_repair[k]=res['finished']-res['started']
      replay = v.pop('pending_replay', None)
      old_best=v['bestscore'];temperature=v['transition'].temperature;candidate_score=None;delta=None;u=None;prob=0.;accepted=False;improved=False;late=bool(r['timeout'] or res['finished']>deadline);t_checked=None
      if not late and time.perf_counter()<deadline:
       fn=env.api.repair;env.api.repair=lambda *args,_r=r,**kw:_r
       try:out=env.step(v['action'],task['repair'],task['seed'],deadline,removal_override=task['removed'] if classic else None)
       finally:env.api.repair=fn
       late=bool(out['timeout']);candidate_score=out['candidate_score']
       if r['feasible'] and not late:
        physical(row,dict(routes=r['routes'],objectives=r['objectives']));physical_count+=1;t_checked=time.perf_counter();late=t_checked>=deadline
       if candidate_score is not None and not late:
        delta=candidate_score-v['before_score'];u=float(v['rng'].random())
       decision=v['transition'].transition(candidate_score,u if u is not None else 0.,feasible=bool(r['feasible'] and candidate_score is not None),on_time=not late)
       accepted=decision['accepted'];prob=decision['probability']
       if accepted:
        env.routes=copy.deepcopy(r['routes']);env.objectives=np.asarray(r['objectives'],float);stats[k]['accepted']+=1;stats[k]['worse']+=int(delta>0)
       else:env.routes=v['before_routes'];env.objectives=v['before_obj']
       if accepted and candidate_score<old_best:
        improved=True;v['bestscore']=candidate_score;v['best_routes']=copy.deepcopy(env.routes);v['best_obj']=env.objectives.copy();stats[k]['improvements']+=1
       env.last_accepted=accepted;env.last_reward=max(0.,old_best-v['bestscore']);env.stagnation=0 if improved else v['before_stagnation']+1
       feedback=dict(out,accepted=(bool(accepted and delta<0) if classic else improved),reward=env.last_reward);s.adaptive.update(*s.pending,feedback,env.score(env.objectives) if classic else v['bestscore'])
       if neural:s.hidden=v['cache_hidden']
       s.step_in_session+=1;s.repair_seconds_since_refresh+=r['seconds']
       if not late and time.perf_counter()<deadline:
        # Only physically validated on-time discoveries enter the shared online archive.
        archive=union(archive,env.archive,active_objectives)
        if r['feasible']:
         point_events.append(dict(seconds=t_checked-timer,objectives=r['objectives']))
         if collecting:
          new_points.append(dict(routes=r['routes'],objectives=r['objectives']))
      else:late=True
      hist_bonus=0.
      if v.get('historical_before') is not None and improved and v['bestscore']<v['historical_before']:
       hist_bonus=.005;v['historical_before']=v['bestscore']
      stats[k]['late']+=int(late);s.pending=None
      if replay is not None and not late:
       replay.update(accepted=bool(accepted), hist_bonus=hist_bonus,
                     step_gain=max(0.,old_best-v['bestscore'])/(1.+abs(old_best)),
                     step_seconds=float(own_wave_seconds), step_rate=0. if dr else v_rate/(1.+abs(old_best)))
       training_rows.append(replay)
      records.append(dict(m=len(active_objectives),direction_stall=stall[k],batch=len(batches),direction=k,step=v['step'],completed_seconds=None if t_checked is None else t_checked-timer,repair_finished_seconds=res['finished']-timer,worker_pid=res['pid'],q=v['action']['q'],mode=v['action'].get('mode'),destroy_index=None if neural else v['action'].get('kind',task['destroy_index']),repair=task['repair'],accepted=accepted,improved_best=improved,worse_accepted=bool(accepted and delta>0),before_score=v['before_score'],candidate_score=candidate_score,current_score=env.score(env.objectives),best_before=old_best,best_after=v['bestscore'],temperature=temperature,delta=delta,uniform=u,probability=prob,feasible=r['feasible'],late=late,best_reward=max(0.,old_best-v['bestscore']),repair_seconds=r['seconds'],candidate_objectives=r['objectives'] if r['feasible'] and not late else None))
     if time.perf_counter()-timer-last_log>=5:
      last_log=time.perf_counter()-timer;write('progress.json',dict(method=method,elapsed=last_log,batches=len(batches),attempts=len(records),archive_size=len(archive),workers=16));print(method,'elapsed',round(last_log,2),'attempts',len(records),'archive',len(archive),flush=True)
    physical_count+=sum(c['feasible']+c['late'] for vs in vnd_sessions for c in vs['counters'].values())
    all_vnd_sessions.extend(vnd_sessions)
    local_seconds=time.perf_counter()-local_started
    completed=[]
    for v in lanes:
     k=v['k']
     before=np.asarray(v['off'].F,float);after=v['best_obj'];gain=max(0.,float(v['s'].env.score(before)-v['s'].env.score(after)))
     complete=(v.get('vnd_complete',False) if method=='vnd' else v['step']==CAP) and not any(r['late'] for r in records[record_start:] if r['direction']==k)
     assert abs(gain-max(0.,v['s'].env.score(before)-v['bestscore']))<1e-10,'Reward disagrees with runtime score'
     receipt=dict(batch=len(batches),direction=k,steps=v['step'],complete=complete,gain=gain,seconds=local_seconds,v_rate=v_rate,net_return=gain-v_rate*local_seconds,before=before.tolist(),after=after.tolist(),weight=search.ref_dirs[k].tolist())
     if complete:completed.append(receipt)
    ids={(r['batch'],r['direction']):r for r in completed}
    for r in training_rows[row_start:]:
     key=(r['batch'],r['expert'])
     if r['batch']==len(batches) and key in ids:
      session_rows.append(r)
      covered.add((r['m'],r['stage']))
    from opportunity import causal_returns
    for key in ids:
     group=sorted([r for r in training_rows[row_start:] if (r['batch'],r['expert'])==key],key=lambda r:r['local_step'])
     if group:
      assert len(group)==CAP
      causal_returns(group)
    if not dr:rate.observe(completed,local_seconds)
    # Deterministic parent/neighbor update in that batch's sampled direction order.
    decomp=alg.decomposition;decomp.dynamic_ideal=ideal;decomp.dynamic_span=span;decomp.reference=ref;decomp.penalty=1.
    committed=[]
    for v in lanes:
     if (len(batches),v['k']) in ids:
      k=v['k'];stats[k]['completed_sessions']+=1
      if historical[k] is None or v['bestscore']<v['historical_start']:
       historical[k]=v['best_obj'].copy();stall[k]=0
      else:stall[k]+=1
    offspring=[]
    for v in lanes:
     if time.perf_counter()>=deadline:break
     if nsga and (len(batches),v['k']) not in ids:
      continue
     off=v['off'];off.set('X',np.asarray([Genome(copy.deepcopy(v['best_routes']),copy.deepcopy(v['best_routes']))],dtype=object));off.set('F',v['best_obj'])
     if nsga:
      offspring.append(off)
     else:
      alg.ideal=np.minimum(alg.ideal,off.F);alg._replace(v['k'],off)
     committed.append(v['k'])
    if nsga and offspring:
     search._random_call(lambda:search.select_survivors(offspring,ideal,span))
    if collecting:
     # Project every audited discovery separately, even if the active M dominated it.
     for other in states:
      other.archive=union(other.archive,new_points,other.search.active)
    else:
     slot.archive=archive
    slot.generation+=1
    if not nsga:search.update_utility(slot.generation)
    batches.append(dict(index=len(batches),m=len(active_objectives),start_seconds=batch_start-timer,end_seconds=time.perf_counter()-timer,order=order,active_directions=[v['k'] for v in lanes],committed_directions=committed,waves=waves,local_steps={str(v['k']):v['step'] for v in lanes}))
    if collecting:batches[-1].update(stage=batch_stage,supplemental=supplemental)
   online_seconds=time.perf_counter()-timer
   if expert_methods:
    assert all(not p.requires_grad and p.grad is None for p in experts.model.parameters())
   for slot in states:
    for p in slot.archive:physical(row,p)
    for p in slot.search.algorithm.pop:physical(row,dict(routes=p.X[0].routes,objectives=p.F))
   audit_budget=online_seconds if collecting else BUDGET
   assert all(r['completed_seconds'] is None or r['completed_seconds']<=audit_budget
              for r in records if r['candidate_objectives'] is not None)
   assert all(e['seconds']<=audit_budget for e in point_events),'Late archive point event'
   slot=states[0]
   report=dict(method=method,split=pool.split,active_objectives=slot.search.active,
               directions=len(slot.search.ref_dirs),reference_directions=slot.search.ref_dirs.tolist(),
               scales=slot.search.base.scales.tolist(),vnd_sessions=all_vnd_sessions,
               iid=IID,seed=SEED,budget_seconds=BUDGET,online_seconds=online_seconds,
               initial_seconds=initial_seconds,initial_population=slot.initial,
               initial_archive=slot.initial_archive,archive=slot.archive,records=records,
               batches=batches,per_direction=slot.stats,physical_audit_passed=True,
               physical_checks_online=physical_count,workers=16,training=False)
   if collecting:
    from collections import Counter
    coverage=Counter((r['m'],r['stage']) for r in session_rows)
    assert set(coverage)==required_coverage, coverage
    report.update(training_overtime_seconds=max(0.,online_seconds-BUDGET),
                  training_supplemental_batches=sum(batch['supplemental'] for batch in batches))
    report['mixed_objective_states']=[dict(m=len(x.search.active),generations=x.generation,
           utility_updates=x.search.utility_updates, population_size=len(x.search.algorithm.pop),
           archive_size=len(x.archive),
           archive_span=np.ptp(np.asarray([p['objectives'] for p in x.archive])[:,x.search.active],axis=0).tolist())
           for x in states]
    report['training_coverage']={f'{m}:{stage}':count for (m,stage),count in sorted(coverage.items())}
    torch.save(dict(rows=session_rows,coverage=report['training_coverage']),O/'session_rollout.pt')
   write('results/'+method+'.json',report);reports.append(report);print(method,'DONE',json.dumps(dict(online_seconds=online_seconds,attempts=len(records),batches=len(batches),archive=len(archive))),flush=True)
  write('COMPLETE.json',dict(passed=True,searches=len(reports),physical_audit=True,
                             common_initial_population=True,active_objectives=objectives[0]))
 finally:
  ex.shutdown(wait=True,cancel_futures=True)

if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback;write('FAILURE.json',dict(error=traceback.format_exc()));raise
