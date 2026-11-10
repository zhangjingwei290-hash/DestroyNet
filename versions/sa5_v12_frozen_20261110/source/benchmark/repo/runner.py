"""Trial dispatch, independently audited completed boundaries and fixed source lock."""
from pathlib import Path
import os,sys,json,subprocess,time,hashlib
R=Path(__file__).resolve().parent.parent
F=Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')
METHODS=('ours_v12','alns','vnd')

def write(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,path)

def plan():return json.loads((R/'plan.json').read_text())

def identity(pid):
 import psutil
 p=psutil.Process(pid)
 return dict(pid=pid,created=p.create_time(),ppid=p.ppid(),cmd=p.cmdline())

def manifest():
 files=sorted(R.glob('*.py'))+[R/'plan.json',R/'PROTOCOL.md']+sorted((R/'repo').glob('*.py'))
 files+=[R/'REUSE_MANIFEST.json']
 files+=sorted((F/'evaluation_source').rglob('*.py'))+sorted((F/'physical').rglob('*.py'))+sorted((F/'checkpoints').glob('direction_*.pt'))
 files+=[F/'evaluation_source/plan.json',F/'evaluation_source/eval_config.json',F/'evaluation_source/boxes.json',Path(plan()['gate'])]
 files+=[F/f'data/test/{iid}.json' for iid in plan()['test_ids']]
 write(R/'SOURCE_MANIFEST.json',dict(files=[dict(windows_path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]))

def verify_manifest():
 d=json.loads((R/'SOURCE_MANIFEST.json').read_text())
 for item in d['files']:
  p=Path(item['windows_path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p)

def run_case(iid,seed,seconds,methods,root,slot=None):
 from audit import audit_result
 methods=list(methods);assert methods and set(methods)<=set(METHODS)
 root=Path(root);root.mkdir(parents=True,exist_ok=True);p=plan();missing=[];loaded=[]
 for method in methods:
  path=root/f'results/{method}.json'
  if path.exists():loaded.append(audit_result(path,iid,seed,seconds,method))
  else:missing.append(method)
 if missing:
  verify_manifest()
  env=dict(os.environ,CASE_ROOT=str(root),CASE_IID=iid,CASE_SEED=str(seed),CASE_SECONDS=str(seconds),METHODS=json.dumps(missing),METHOD_WEIGHTS='{}',STAGE_MANIFEST=str(R/'SOURCE_MANIFEST.json'),CHECKPOINT_ROOT=str(F/'checkpoints'),DATA_SPLIT='test',GATE_PATH=p['gate'],CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
  if slot is not None:
   islands={'a':([6,7],[8,9,10,11,12,13]),'b':([14,15],[0,1,2,3,4,5])}
   parent,workers=islands[slot];env.update(PARENT_AFFINITY=json.dumps(parent),WORKER_CPUS=json.dumps(workers))
  for key in ('TRAIN_CAPTURE','SESSION_ROLLOUT','SEGMENTED','OWNER_PID','OWNER_CREATED'):env.pop(key,None)
  stamp=time.time_ns()
  with (root/f'stdout_{stamp}.log').open('wb') as out,(root/f'stderr_{stamp}.log').open('wb') as err:
   child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(R/'repo'/('evaluate_v12.py' if missing==['ours_v12'] else 'evaluate_case.py'))],env=env,stdout=out,stderr=err)
   meta=dict(**identity(child.pid),root=str(root),iid=iid,seed=seed,methods=missing,seconds=seconds,stdout=str(root/f'stdout_{stamp}.log'),stderr=str(root/f'stderr_{stamp}.log'))
   write(R/(f'active_child_{slot}.json' if slot else 'active_child.json'),meta);write(root/'process.json',meta)
   code=child.wait()
  if code:raise RuntimeError(f"Trial failed: {root}, exit {code}; "+(root/f'stderr_{stamp}.log').read_text(encoding='utf8')[-6000:])
  for method in missing:loaded.append(audit_result(root/f'results/{method}.json',iid,seed,seconds,method))
  verify_manifest()
 assert all(x['initial_population']==loaded[0]['initial_population'] for x in loaded),'Common initial population differs'
 write(root/'BOUNDARY_AUDIT.json',dict(passed=True,iid=iid,seed=seed,seconds=seconds,methods=methods,initial_population=loaded[0]['initial_population'],common_initial_population=True,physical=True,workers=16))
 if root.name in METHODS and root.parent.name==str(seed):
  boundaries=[]
  for candidate in METHODS:
   path=root.parent/candidate/'BOUNDARY_AUDIT.json'
   if path.exists():boundaries.append(json.loads(path.read_text()))
  assert all(x['initial_population']==boundaries[0]['initial_population'] for x in boundaries),'Cross-method common initial population differs'
  write(root.parent/'INITIAL_AUDIT.json',dict(passed=True,iid=iid,seed=seed,methods=[x['methods'][0] for x in boundaries],common_initial_population=True))
 return [dict(iid=iid,n=int(iid.split('-')[0]),seed=seed,method=method,path=str(root/f'results/{method}.json')) for method in methods]


def run_paired(iid,seed,seconds,root):
 """At most one GPU search and one classical search, on disjoint CPU islands."""
 import psutil
 from concurrent.futures import ThreadPoolExecutor
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 with ThreadPoolExecutor(max_workers=2) as ex:
  a=ex.submit(run_case,iid,seed,seconds,['ours_v12'],root/'ours_v12','a')
  available=psutil.virtual_memory().available
  threshold=float(plan().get('runtime',{}).get('minimum_free_gib',6.));parallel=available>=threshold*1024**3
  write(root/'parallel_dispatch.json',dict(parallel=parallel,available_before_second=available,minimum_free_bytes=threshold*1024**3,islands=dict(a=dict(parent=[6,7],workers=list(range(6))),b=dict(parent=[14,15],workers=list(range(8,14)))),gpu_searches=1))
  if parallel:
   b=ex.submit(run_case,iid,seed,seconds,['alns','vnd'],root/'controls','b');records=a.result()+b.result()
  else:
   records=a.result()+run_case(iid,seed,seconds,['alns','vnd'],root/'controls','b')
 from audit import audit_result
 initials=[]
 for ref in records:
  d=audit_result(ref['path'],iid,seed,seconds,ref['method']);initials.append(d['initial_population'])
 assert all(x==initials[0] for x in initials),'Cross-island common initial population differs'
 write(root/'PAIRED_AUDIT.json',dict(passed=True,methods=list(METHODS),iid=iid,seed=seed,budget=seconds,common_initial_population=True,resource_isolation=True))
 return records


def formal_case_root(iid,seed,method):
 return R/'formal'/iid/str(seed)/method

def run_formal_case(iid,seed,method,slot):
 return run_case(iid,seed,float(plan()['budgets'][iid]),[method],formal_case_root(iid,seed,method),slot)[0]

def check_parallel_memory(phase):
 import psutil
 p=plan();threshold=float(p.get('runtime',{}).get('minimum_free_gib',6.))
 available=psutil.virtual_memory().available
 receipt=dict(phase=phase,time=time.time(),available_gib=available/1024**3,minimum_free_gib=threshold,passed=available>=threshold*1024**3)
 write(R/'resource_preflight.json',receipt)
 if not receipt['passed']:raise RuntimeError(f"Insufficient free memory for two fixed-resource lanes: {receipt['available_gib']:.2f} GiB < {threshold:.2f} GiB")
 return receipt

def run_report_subprocess(kind,records_path,output):
 """Reports run only at a search barrier, outside timed trial budgets."""
 if kind not in ('pair','three_way'):raise ValueError(kind)
 script=R/'repo'/('priority_reports.py' if kind=='pair' else 'reports.py')
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
 for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):env[key]='1'
 stamp=time.time_ns();logs=R/'report_logs';logs.mkdir(exist_ok=True)
 with (logs/f'{kind}_{stamp}.stdout.log').open('wb') as out,(logs/f'{kind}_{stamp}.stderr.log').open('wb') as err:
  c=subprocess.Popen([sys.executable,'-B','-X','utf8',str(script),str(records_path),str(output)],env=env,stdout=out,stderr=err)
  write(R/'active_report.json',dict(**identity(c.pid),kind=kind,records=str(records_path),output=str(output)))
  code=c.wait()
 if code:raise RuntimeError(f"{kind} reporting failed with exit {code}: "+(logs/f'{kind}_{stamp}.stderr.log').read_text(encoding='utf8')[-6000:])
