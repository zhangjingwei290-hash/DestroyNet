"""Finish the isolated neural queue before the user-authorized dual classical queue."""
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,time,hashlib,traceback,shutil,threading,csv
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
E=Path(__file__).resolve().parent;R=E.parents[1]
sys.path.insert(0,str(R/'repo'))
import subprocess
from types import SimpleNamespace
import runner
from runner import write,identity,verify_manifest,plan,run_case,run_report_subprocess

def start_without_console(*args, **kwargs):
 return subprocess.Popen(*args, creationflags=subprocess.CREATE_NO_WINDOW, **kwargs)

runner.subprocess = SimpleNamespace(Popen=start_without_console)

def verify_continuation():
 for x in json.loads((E/'CONTINUATION_MANIFEST.json').read_text())['files']:
  assert hashlib.sha256(Path(x['path']).read_bytes()).hexdigest()==x['sha256'],x['path']

def neural_summary(seed,records,index):
 selected=[x for x in records if x['method']=='ours_v12' and x['seed']==seed];assert len(selected)==45
 rows=[]
 for ref in selected:
  d=json.loads(Path(ref['path']).read_text());stats=d['per_direction'];a=d['archive']
  rows.append(dict(iid=ref['iid'],seed=seed,budget=d['budget_seconds'],online_seconds=d['online_seconds'],batches=len(d['batches']),attempts=sum(x['attempts'] for x in stats),archive_points=len(a),**{f'best_objective_{j+1}':min(x['objectives'][j] for x in a) for j in range(5)}))
 out=R/'neural_stage'/f'seed_{index+1}';out.mkdir(parents=True,exist_ok=True)
 with (out/'per_instance.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write(out/'SUMMARY.json',dict(passed=True,method='ours_v12',seed=seed,instances=45,neural_completed=sum(x['method']=='ours_v12' for x in records),final_neural_target=900,independent_physical_audit=True,table='per_instance.csv',comparative_indicators='three-method common-reference HV/IGD+ follows completion of paired ALNS/VND results'))
 (out/'REPORT.md').write_text(f'# 神经组阶段结果\n\nseed {seed}：45/45实例完成并独立审计。全队列神经完成{sum(x["method"]=="ours_v12" for x in records)}/900。逐实例批次、动作、在线耗时、档案数与各目标最小值见per_instance.csv。单目标最小值可来自不同解。三方法同参考HV/IGD+随对应ALNS/VND齐全后生成。\n',encoding='utf-8')

def main():
 import psutil
 psutil.Process().cpu_affinity([14,15]);verify_manifest();verify_continuation();assert json.loads((E/'DRAIN_COMPLETE.json').read_text())['passed'];p=plan()
 with (E/'claim.json').open('x',encoding='utf8') as f:json.dump(identity(os.getpid()),f,indent=2)
 write(R/'process.json',identity(os.getpid()));write(R/'STARTED.json',dict(**identity(os.getpid()),time=time.time(),total=2700,training=False,reused=81,continuation=str(E),order='neural_single900_then_classical_dual1800'))
 records=json.loads((R/'completed.json').read_text());seen={(x['iid'],x['seed'],x['method']) for x in records};assert len(seen)==len(records)
 def progress(phase,**kw):
  counts={m:sum(x['method']==m for x in records) for m in p['methods']}
  write(R/'progress.json',dict(phase=phase,completed=len(records),total=2700,reused=81,new_completed=len(records)-81,counts=counts,neural_completed=counts['ours_v12'],neural_total=900,classical_completed=counts['alns']+counts['vnd'],classical_total=1800,time=time.time(),continuation=str(E),**kw))
 def add(ref):
  key=(ref['iid'],ref['seed'],ref['method']);assert key not in seen;seen.add(key);records.append(ref);write(R/'completed.json',records)
 progress('neural_single',lanes=1,active={})
 for index,seed in enumerate(p['search_seeds']):
  for iid in p['test_ids']:
   if (iid,seed,'ours_v12') in seen:continue
   progress('neural_single',seed=seed,neural_seeds_completed=index,lanes=1,active={'a':dict(iid=iid,seed=seed,method='ours_v12')})
   ref=run_case(iid,seed,float(p['budgets'][iid]),['ours_v12'],R/'formal'/iid/str(seed)/'ours_v12','a')[0];add(ref)
   progress('neural_single',seed=seed,neural_seeds_completed=index,lanes=1,active={})
  progress('neural_stage_report',seed=seed,neural_seeds_completed=index+1,lanes=1,active={});neural_summary(seed,records,index)
 assert sum(x['method']=='ours_v12' for x in records)==900
 neural=[x for x in records if x['method']=='ours_v12'];write(R/'neural_completed.json',neural)
 write(R/'NEURAL_COMPLETE.json',dict(passed=True,completed=900,instances=45,seeds=p['search_seeds'],single_search=True,checkpoint=p['gate'],training=False,independent_physical_audit=True,time=time.time(),stage_reports='neural_stage'))
 verify_manifest();verify_continuation()
 write(E/'CLASSICAL_STARTED.json',dict(time=time.time(),lanes=2,methods=['alns','vnd'],authorization=str(E/'AUTHORIZATION.json'),neural_completed=900))
 for index,seed in enumerate(p['search_seeds']):
  queue=deque((iid,m) for iid in p['test_ids'] for m in ('alns','vnd') if (iid,seed,m) not in seen)
  lock=threading.Lock();stop=threading.Event();errors=[];active={}
  def work(slot):
   while not stop.is_set():
    with lock:
     if not queue:return
     iid,method=queue.popleft();active[slot]=dict(iid=iid,seed=seed,method=method)
     progress('classical_dual',seed=seed,seeds_completed=index,lanes=2,active=dict(active))
    try:
     ref=run_case(iid,seed,float(p['budgets'][iid]),[method],R/'formal'/iid/str(seed)/method,slot)[0]
     with lock:
      add(ref);active.pop(slot,None);progress('classical_dual',seed=seed,seeds_completed=index,lanes=2,active=dict(active))
    except BaseException:
     with lock:
      errors.append(dict(slot=slot,iid=iid,seed=seed,method=method,error=traceback.format_exc()));stop.set();write(E/'DISPATCH_FAILURE.json',dict(errors=errors,completed=len(records),active=dict(active)))
     return
  with ThreadPoolExecutor(2) as ex:
   jobs=[ex.submit(work,slot) for slot in ('a','b')]
   for job in jobs:job.result()
  if errors:raise RuntimeError(json.dumps(errors,ensure_ascii=False))
  selected=[x for x in records if x['seed'] in p['search_seeds'][:index+1]];assert len(selected)==(index+1)*135
  progress('reporting',seed=seed,seeds_completed=index+1,lanes=0,active={})
  inp=R/'report_inputs'/f'neural_first_seed_{index+1}.json';write(inp,selected)
  out=R/'analysis' if index==19 else R/'analysis_interim'/f'seed_{index+1}'
  run_report_subprocess('three_way',inp,out)
  audit=json.loads((out/'AUDIT.json').read_text());assert audit['passed'] and audit['runs']==len(selected)
  shutil.copy2(out/'three_way/REPORT.md',out/'REPORT.md')
  for name in ('macro','per_instance','per_run','tests','win_tie_loss','behavior'):shutil.copy2(out/f'three_way/{name}.csv',out/f'{name}.csv')
  with (out/'REPORT.md').open('a',encoding='utf8') as f:f.write('\nCai2026表3时间预算，固定V12 Cycle4与16专家；45IID×20seed。神经组正式结果全为单路；ALNS/VND在神经900份完成后按用户授权使用双路、每路原CPU配额。复用的81份与全部正式单路神经结果均不含吞吐技术检查。各阶段参考集随覆盖变化；VND邻域枚举不等价于一次破坏修复动作。\n')
 assert len(records)==2700
 audit=json.loads((R/'analysis/AUDIT.json').read_text());assert audit['runs']==2700 and audit['instances']==45 and audit['paired_groups']==900
 verify_manifest();verify_continuation()
 for x in json.loads((R/'REUSE_MANIFEST.json').read_text())['records']:assert hashlib.sha256(Path(x['path']).read_bytes()).hexdigest()==x['sha256']
 write(R/'COMPLETE.json',dict(passed=True,completed=2700,reused=81,new_runs=2619,instances=45,seeds=p['search_seeds'],methods=p['methods'],training=False,audit='analysis/AUDIT.json',report='analysis/REPORT.md',continuation=str(E)))
 progress('complete',seeds_completed=20,lanes=0,active={})
if __name__=='__main__':
 try:main()
 except BaseException:
  write(R/'FAILURE.json',dict(error=traceback.format_exc(),time=time.time(),continuation=str(E)));raise
