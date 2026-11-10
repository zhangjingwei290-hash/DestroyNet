"""Fixed-budget 45-IID evaluation with calibrated disjoint CPU lanes."""
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,time,shutil,traceback,threading
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'repo'))
from runner import write,identity,verify_manifest,plan,run_case,run_report_subprocess

def calibration(p,progress):
 rows=[]
 for iid in p['runtime']['calibration_iids']:
  budget=float(p['budgets'][iid]);seed=p['search_seeds'][0]
  for method,slot in [('ours_v12','a'),('alns','b')]:
   progress('calibration',iid=iid,method=method,condition='solo',technical_completed=len(rows),technical_total=12)
   ref=run_case(iid,seed,budget,[method],R/'technical'/'solo'/iid/method,slot)[0]
   d=json.loads(Path(ref['path']).read_text());rows.append(dict(condition='solo',iid=iid,method=method,batches=len(d['batches']),attempts=sum(x['attempts'] for x in d['per_direction'])))
  progress('calibration',iid=iid,condition='dual',technical_completed=len(rows),technical_total=12)
  with ThreadPoolExecutor(2) as ex:
   jobs=[ex.submit(run_case,iid,seed,budget,[method],R/'technical'/'dual'/iid/method,slot) for method,slot in [('ours_v12','a'),('alns','b')]]
   for job in jobs:
    ref=job.result()[0];d=json.loads(Path(ref['path']).read_text());rows.append(dict(condition='dual',iid=iid,method=ref['method'],batches=len(d['batches']),attempts=sum(x['attempts'] for x in d['per_direction'])))
  write(R/'CALIBRATION_PROGRESS.json',dict(rows=rows,excluded_from_formal=True))
 checks=[]
 for method in ('ours_v12','alns'):
  solo=[x for x in rows if x['method']==method and x['condition']=='solo'];dual=[x for x in rows if x['method']==method and x['condition']=='dual']
  checks.append(dict(method=method,solo_batches=sum(x['batches'] for x in solo),dual_batches=sum(x['batches'] for x in dual),solo_attempts=sum(x['attempts'] for x in solo),dual_attempts=sum(x['attempts'] for x in dual),per_iid_batch_guard=all(next(x for x in dual if x['iid']==s['iid'])['batches']>=s['batches']-1 for s in solo)))
 passed=all(x['dual_batches']>=x['solo_batches'] and x['dual_attempts']>=x['solo_attempts'] and x['per_iid_batch_guard'] for x in checks)
 write(R/'PERFORMANCE_CALIBRATION.json',dict(passed=passed,selected_lanes=2 if passed else 1,checks=checks,rows=rows,excluded_from_formal=True,scope='current-machine fixed seed per-scale throughput; no claim of identical timed trajectories'))
 return 2 if passed else 1

def main():
 import psutil
 psutil.Process().cpu_affinity([14,15]);verify_manifest();p=plan()
 with (R/'formal_claim.json').open('x',encoding='utf8') as f:json.dump(identity(os.getpid()),f,indent=2)
 write(R/'process.json',identity(os.getpid()))
 write(R/'STARTED.json',dict(**identity(os.getpid()),time=time.time(),total=2700,training=False,reused=81))
 records=json.loads((R/'reused_completed.json').read_text());seen={(x['iid'],x['seed'],x['method']) for x in records};lock=threading.Lock();stop=threading.Event();errors=[]
 def progress(phase,**kw):
  write(R/'progress.json',dict(phase=phase,completed=len(records),total=2700,reused=81,new_completed=len(records)-81,counts={m:sum(x['method']==m for x in records) for m in p['methods']},time=time.time(),**kw))
 write(R/'completed.json',records);progress('preflight')
 lanes=calibration(p,progress);write(R/'RUNTIME_SELECTION.json',dict(lanes=lanes,a=dict(parent=[6,7],workers=list(range(8,14))),b=dict(parent=[14,15],workers=list(range(6))) if lanes==2 else None))
 for index,seed in enumerate(p['search_seeds']):
  ours=deque((iid,'ours_v12') for iid in p['test_ids'] if (iid,seed,'ours_v12') not in seen)
  controls=deque((iid,m) for iid in p['test_ids'] for m in ('alns','vnd') if (iid,seed,m) not in seen)
  active={}
  def work(slot):
   while not stop.is_set():
    with lock:
     queue=ours if slot=='a' and ours else controls
     if not queue:return
     iid,method=queue.popleft();active[slot]=dict(iid=iid,seed=seed,method=method)
     progress('evaluation',seed=seed,seeds_completed=index,lanes=lanes,active=dict(active))
    try:
     ref=run_case(iid,seed,float(p['budgets'][iid]),[method],R/'formal'/iid/str(seed)/method,slot)[0]
     with lock:
      key=(iid,seed,method);assert key not in seen;seen.add(key);records.append(ref);write(R/'completed.json',records);active.pop(slot,None)
      progress('evaluation',seed=seed,seeds_completed=index,lanes=lanes,active=dict(active))
    except BaseException:
     with lock:
      errors.append(dict(slot=slot,iid=iid,seed=seed,method=method,traceback=traceback.format_exc()));stop.set();write(R/'DISPATCH_FAILURE.json',dict(errors=errors,completed=len(records),active=dict(active)))
     return
  with ThreadPoolExecutor(lanes) as ex:
   jobs=[ex.submit(work,slot) for slot in (('a','b') if lanes==2 else ('a',))]
   for j in jobs:j.result()
  if errors:raise RuntimeError(json.dumps(errors,ensure_ascii=False))
  selected=[x for x in records if x['seed'] in p['search_seeds'][:index+1]]
  assert len(selected)==(index+1)*45*3
  progress('reporting',seed=seed,seeds_completed=index+1,lanes=lanes,active={})
  inp=R/'report_inputs'/f'seed_{index+1}.json';write(inp,selected)
  out=R/'analysis' if index==19 else R/'analysis_interim'/f'seed_{index+1}'
  run_report_subprocess('three_way',inp,out)
  audit=json.loads((out/'AUDIT.json').read_text());assert audit['passed'] and audit['runs']==len(selected)
  shutil.copy2(out/'three_way/REPORT.md',out/'REPORT.md')
  for name in ('macro','per_instance','per_run','tests','win_tie_loss','behavior'):shutil.copy2(out/f'three_way/{name}.csv',out/f'{name}.csv')
  with (out/'REPORT.md').open('a',encoding='utf8') as f:f.write('\nCai2026表3逐IID预算；45IID×20预声明seed，V12冻结Cycle4。已完成9IID×3seed的81份完整档案只读复用，其余新运行。各阶段参考集随覆盖变化。VND邻域枚举与破坏修复动作不是等价次数。资源模式见PERFORMANCE_CALIBRATION.json及RUNTIME_SELECTION.json。\n')
 assert len(records)==2700
 audit=json.loads((R/'analysis/AUDIT.json').read_text());assert audit['runs']==2700 and audit['instances']==45 and audit['paired_groups']==900
 verify_manifest()
 for item in json.loads((R/'REUSE_MANIFEST.json').read_text())['records']:
  import hashlib
  assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
 write(R/'COMPLETE.json',dict(passed=True,completed=2700,reused=81,new_runs=2619,instances=45,seeds=p['search_seeds'],methods=p['methods'],training=False,audit='analysis/AUDIT.json',report='analysis/REPORT.md'))
 progress('complete',seeds_completed=20,lanes=lanes,active={})
if __name__=='__main__':
 try:main()
 except BaseException:
  write(R/'FAILURE.json',dict(error=traceback.format_exc(),time=time.time()));raise
