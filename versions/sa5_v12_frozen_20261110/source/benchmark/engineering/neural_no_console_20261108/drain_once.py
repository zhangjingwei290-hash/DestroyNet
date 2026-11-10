"""Finish the current trial and transfer the dispatcher at a completed boundary."""
from pathlib import Path
import sys,json,time,traceback
import psutil
E=Path(__file__).resolve().parent;R=E.parents[1]
sys.path.insert(0,str(R/'repo'))
from runner import write,identity,verify_manifest,plan
from audit import audit_result

def main():
 psutil.Process().cpu_affinity([14,15]);verify_manifest();p=plan()
 if (E/'DRAIN_COMPLETE.json').exists():raise RuntimeError('Boundary handoff already completed')
 meta=json.loads((R/'process.json').read_text());owner=psutil.Process(meta['pid'])
 assert abs(owner.create_time()-meta['created'])<.01 and owner.cmdline()==meta['cmd'] and owner.ppid()==meta['ppid']
 snapshot=dict(owner=meta,progress=json.loads((R/'progress.json').read_text()),time=time.time())
 assert meta['pid']==41852 and snapshot['progress']['phase']=='neural_single'
 assert (R/'engineering/neural_first_20261108/claim.json').exists()
 owner.suspend();snapshot['suspended']=True
 children=[]
 for c in owner.children():
  if c.create_time()<owner.create_time():continue
  cmd=c.cmdline()
  if any(str(R/'repo'/name) in cmd for name in ('evaluate_v12.py','evaluate_case.py')):children.append(identity(c.pid))
 snapshot['active_evaluators']=children;write(E/'STOP_DISPATCH.json',snapshot)
 print(json.dumps(dict(phase='draining',evaluators=children)),flush=True)
 for child in children:
  c=psutil.Process(child['pid']);assert abs(c.create_time()-child['created'])<.01 and c.cmdline()==child['cmd']
  while c.is_running():
   try:
    if c.status()==psutil.STATUS_ZOMBIE:break
   except psutil.NoSuchProcess:break
   time.sleep(.5)
 records=json.loads((R/'completed.json').read_text());seen={(x['iid'],int(x['seed']),x['method']) for x in records};recovered=[]
 for path in (R/'formal').glob('*/*/*/results/*.json'):
  iid,seed,method,_,name=path.relative_to(R/'formal').parts;seed=int(seed)
  if method not in p['methods'] or name!=method+'.json':continue
  if (iid,seed,method) in seen:continue
  d=audit_result(path,iid,seed,p['budgets'][iid],method)
  ref=dict(iid=iid,n=int(iid.split('-')[0]),seed=seed,method=method,path=str(path));records.append(ref);recovered.append(ref);seen.add((iid,seed,method))
  write(path.parent.parent/'BOUNDARY_AUDIT.json',dict(passed=True,iid=iid,seed=seed,seconds=p['budgets'][iid],methods=[method],initial_population=d['initial_population'],physical=True,workers=16,common_initial_population=True))
 for child in children:
  case=json.loads((R/'active_child_a.json').read_text())
  assert (Path(case['root'])/'results'/f"{case['methods'][0]}.json").exists(),'Active result missing; inspect stderr before any continuation'
 assert not [c for c in owner.children() if c.create_time()>=owner.create_time() and 'python' in c.name().lower()]
 assert abs(owner.create_time()-meta['created'])<.01 and owner.cmdline()==meta['cmd'];owner.terminate();owner.wait(timeout=15)
 write(R/'completed.json',records)
 for name in ('process.json','STARTED.json','progress.json'):
  path=R/name
  if path.exists():write(E/('previous_'+name),json.loads(path.read_text()))
 write(E/'DRAIN_COMPLETE.json',dict(passed=True,previous_owner=meta,recovered=recovered,completed=len(records),time=time.time(),no_search_interrupted=True,source_lock_preserved=True))
 write(R/'progress.json',dict(phase='handoff_neural_first',completed=len(records),total=2700,counts={m:sum(x['method']==m for x in records) for m in p['methods']},time=time.time()))
 print(json.dumps(dict(passed=True,completed=len(records),recovered=len(recovered))),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  write(E/'DRAIN_FAILURE.json',dict(error=traceback.format_exc(),time=time.time()));raise
