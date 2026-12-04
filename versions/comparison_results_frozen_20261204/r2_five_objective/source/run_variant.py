"""Single seed of one method: 45 new searches, three workers; no neural model loads."""
from campaign_common import ROOT,read,write,sha,check_lock,identity,header,paths,source_manifest_path
import os,sys,time,copy,traceback,argparse,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import psutil,numpy as np,torch
from run import load_config
from bench import Pool,initial,reset
CTX=None

def init_worker(assignments,method,smoke):
 global CTX
 psutil.Process().cpu_affinity(assignments.get(timeout=30));torch.set_num_threads(1);torch.set_num_interop_threads(1);check_lock()
 plan=read(ROOT/'plan.json');cfg=load_config(ROOT/'eval_config.json');cfg.project_root=str(ROOT/'physical');cfg.device='cpu'
 CTX=(cfg,Pool(cfg,plan),plan,method,smoke)
 write(ROOT/'workers'/f'{os.getpid()}.json',dict(**identity(),phase='ready',method=method,smoke=smoke,gpu_used=False))

def job(task):
 cfg,pool,plan,method,smoke=CTX;iid,seed=task;record=ROOT/'workers'/f'{os.getpid()}.json'
 write(record,dict(**identity(),phase='running',method=method,smoke=smoke,iid=iid,seed=seed,started=time.time()))
 raw,compact=paths(method,iid,seed,smoke);assert not raw.exists() and not compact.exists(),'Refuse overwrite'
 if psutil.virtual_memory().available<2*1024**3:raise RuntimeError('RAM below2GB')
 from search_variants import Search
 reset(seed);parameters=plan['random_q_parameters'] if method=='alns_random_q' else {}
 search=Search(pool,iid,cfg,seed,None,method=method,parameters=parameters,seconds=16. if smoke else None);init=initial(search)
 ref=header(iid,plan['search_seeds'][0] if smoke else seed)
 if not smoke:assert init==ref['initial_population'] and search.budget==ref['budget_seconds']
 else:
  # Smoke has its own diagnostic seed. Confirm the full-budget common start separately in preflight.
  assert len(init['routes'])==16
 assert search.base.scales.tolist()==ref['physical_scale'] and search.base.offset.tolist()==ref['physical_offset']
 search.run();report=search.report()
 report.update(method=method,initial_population=init,scope=plan['scope'],technical_smoke=smoke,parameters=parameters,
  worker_identity=identity(),gpu_used=False,neural_weights_loaded=False,numeric_threads=1,baseline_source_revision='unchanged_original_MOEAD_fixed_physical_plus_search_variant',source_manifest_sha256=sha(source_manifest_path()),original_source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),plan_sha256=sha(ROOT/'plan.json'),
  desktop_hardware='same desktop as frozen R2; later load epoch; CPU-only baseline',steps_recorded=len(report['records']))
 write(raw,report)
 side={k:v for k,v in report.items() if k not in ['records','variation_events','point_events']};side.update(raw_bytes=raw.stat().st_size,raw_sha256=sha(raw));write(compact,side)
 write(record,dict(**identity(),phase='ready',method=method,smoke=smoke,last_iid=iid,last_seed=seed))
 return dict(iid=iid,seed=seed,method=method,archive=len(report['archive']),seconds=report['search_seconds'],records=len(report['records']),raw_sha256=side['raw_sha256'])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['vnd','alns_random_q'],required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 psutil.Process().cpu_affinity([14,15]);check_lock();plan=read(ROOT/'plan.json')
 if args.smoke:assert args.seed==20261022;ids=plan['smoke']['iids']
 else:assert args.seed in plan['search_seeds'] and read(ROOT/'PREFLIGHT.json')['passed'];ids=plan['test_ids']
 out=ROOT/('technical_smoke' if args.smoke else 'evaluation')/args.method;out.mkdir(parents=True,exist_ok=True)
 write(out/'process.json',dict(**identity(),method=args.method,seed=args.seed,smoke=args.smoke,expected_runs=len(ids)))
 ctx=mp.get_context('spawn');q=ctx.Queue()
 for affinity in plan['worker_affinities']:q.put(affinity)
 ex=ProcessPoolExecutor(3,mp_context=ctx,initializer=init_worker,initargs=(q,args.method,args.smoke));pending={};iterator=iter(ids);done=[]
 def add():
  try:iid=next(iterator)
  except StopIteration:return
  pending[ex.submit(job,(iid,args.seed))]=dict(iid=iid,seed=args.seed,dispatched=time.time())
 try:
  for _ in range(min(3,len(ids))):add()
  while pending:
   finished,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
   for f in finished:
    pending.pop(f);d=f.result();done.append(d);print(d,flush=True);add()
   write(out/'progress.json',dict(method=args.method,seed=args.seed,smoke=args.smoke,completed=len(done),total=len(ids),active=list(pending.values()),time=time.time(),memory_available=psutil.virtual_memory().available))
  ex.shutdown(wait=True)
  write(out/f'seed_{args.seed}_SEARCH_COMPLETE.json',dict(completed=True,method=args.method,seed=args.seed,runs=len(done),smoke=args.smoke,source_manifest_sha256=sha(source_manifest_path()),original_source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json')))
 except BaseException:
  write(out/'FAILURE.json',dict(**identity(),method=args.method,seed=args.seed,completed=len(done),traceback=traceback.format_exc(),pending=list(pending.values())))
  for p in (ex._processes or {}).values():
   try:p.terminate()
   except Exception:pass
  ex.shutdown(wait=False,cancel_futures=True);raise
if __name__=='__main__':mp.freeze_support();main()
