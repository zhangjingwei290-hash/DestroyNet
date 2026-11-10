"""One lightweight status snapshot; no model, result trace, or source hashing."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
import json,os,sys,time,subprocess,shutil
import psutil

R=Path(__file__).resolve().parent
TZ=timezone(timedelta(hours=8))

def read(path):
 path=Path(path)
 if not path.exists():return None
 return json.loads(path.read_text(encoding='utf8'))

def tail(path,limit=2500):
 if not path:return ''
 path=Path(path)
 if not path.exists():return ''
 with path.open('rb') as f:
  f.seek(max(0,path.stat().st_size-limit));return f.read().decode('utf8',errors='replace')

def matches(meta,p):
 if not meta:return False,'no_metadata'
 try:
  if abs(p.create_time()-float(meta['created']))>=.01:return False,'creation_time_mismatch'
  if p.cmdline()!=meta['cmd']:return False,'command_mismatch'
  if meta.get('ppid') is not None and p.ppid()!=meta['ppid']:return False,'parent_mismatch'
  return True,'verified'
 except (psutil.NoSuchProcess,psutil.AccessDenied):return False,'exited_or_unavailable'

def inspect(meta,owner=None):
 if not meta:return dict(verified=False,reason='no_metadata',processes=[])
 try:p=psutil.Process(meta['pid'])
 except psutil.NoSuchProcess:return dict(verified=False,reason='exited',processes=[])
 ok,reason=matches(meta,p)
 if not ok:return dict(verified=False,reason=reason,pid=meta['pid'],processes=[])
 if owner and meta.get('ppid')!=owner.get('pid'):
  return dict(verified=False,reason='not_current_coordinator_child',pid=meta['pid'],processes=[])
 processes=[];stack=[p]
 while stack:
  proc=stack.pop()
  try:
   created=proc.create_time();times=proc.cpu_times()
   processes.append(dict(pid=proc.pid,created=created,ppid=proc.ppid(),cmd=proc.cmdline(),cpu_seconds=times.user+times.system,rss=proc.memory_info().rss,status=proc.status(),affinity=proc.cpu_affinity()))
   stack.extend(c for c in proc.children() if c.create_time()>=created and c.ppid()==proc.pid)
  except (psutil.NoSuchProcess,psutil.AccessDenied):continue
 return dict(verified=True,reason=reason,pid=meta['pid'],processes=processes)

def sample_cpu(items,seconds=.25):
 started=time.monotonic();time.sleep(seconds);elapsed=time.monotonic()-started
 for item in items:
  for row in item.get('processes',[]):
   try:
    p=psutil.Process(row['pid'])
    if abs(p.create_time()-row['created'])>=.01:continue
    t=p.cpu_times();new=t.user+t.system
    row['sample_cpu_percent']=max(0.,100*(new-row['cpu_seconds'])/elapsed)
    row['cpu_seconds']=new
   except (psutil.NoSuchProcess,psutil.AccessDenied):continue
  item['sample_cpu_percent']=sum(p.get('sample_cpu_percent',0.) for p in item.get('processes',[]))
  item['sum_reported_rss_bytes']=sum(p['rss'] for p in item.get('processes',[]))

def gpu_status():
 exe=shutil.which('nvidia-smi')
 if not exe:return None
 try:
  p=subprocess.run([exe,'--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
  return dict(returncode=p.returncode,query='index,name,gpu_percent,memory_used_MiB,memory_total_MiB',rows=p.stdout.strip().splitlines())
 except (OSError,subprocess.TimeoutExpired):return dict(available=False)

def snapshot():
 psutil.Process().cpu_affinity([14,15])
 progress=read(R/'progress.json') or {};started=read(R/'STARTED.json') or {};owner=read(R/'process.json')
 coordinator=inspect(owner)
 slots={}
 for slot in ('a','b','single'):
  meta=read(R/('active_child.json' if slot=='single' else f'active_child_{slot}.json'));item=inspect(meta,owner if coordinator['verified'] else None)
  item['metadata']=meta
  if meta:
   item['trial_progress']=read(Path(meta['root'])/'progress.json') if meta.get('root') else None
   item['stdout_tail']=tail(meta.get('stdout'));item['stderr_tail']=tail(meta.get('stderr'))
  slots[slot]=item
 reporting=inspect(read(R/'active_report.json'),owner if coordinator['verified'] else None)
 sample_cpu([coordinator,*slots.values(),reporting])
 # Coordinator tree contains the child slots; do not add their totals a second time.
 completed=read(R/'completed.json') or []
 counts=dict(Counter(r['method'] for r in completed))
 failure=read(R/'FAILURE.json');failure_path=R/'FAILURE.json'
 run_started=float(started.get('time',owner.get('created',0.) if owner else 0.))
 failure_current=bool(failure and run_started and failure_path.stat().st_mtime>=run_started)
 complete=read(R/'COMPLETE.json')
 primary=read(R/'PRIMARY_COMPLETE.json')
 phase=progress.get('phase','not_started')
 health='complete' if complete and complete.get('passed') else 'failed' if failure_current else 'running' if coordinator['verified'] else 'not_running'
 mem=psutil.virtual_memory()
 return dict(check_time=datetime.now(TZ).isoformat(),phase=phase,health=health,progress=progress,completed_count=len(completed),counts=counts,primary_complete=primary,complete=complete,coordinator=coordinator,slots=slots,reporting=reporting,resources=dict(cpu_logical=psutil.cpu_count(),cpu_physical=psutil.cpu_count(logical=False),available_memory_bytes=mem.available,total_memory_bytes=mem.total,gpu=gpu_status()),failure_current=failure_current,failure=failure if failure_current else None,historical_failure_present=bool(failure and not failure_current))

def main():
 current=snapshot();path=R/'monitor_state.json';previous=read(path) or {}
 old=previous.get('current_snapshot');last_cpu={(p['pid'],p['created']):p['cpu_seconds'] for p in (old or {}).get('coordinator',{}).get('processes',[])}
 current['cpu_seconds_since_previous_check']=sum(max(0.,p['cpu_seconds']-last_cpu.get((p['pid'],p['created']),p['cpu_seconds'])) for p in current['coordinator'].get('processes',[])) if old else None
 state=dict(last_check=current['check_time'],last_notification=previous.get('last_notification'),previous_snapshot=old,current_snapshot=current)
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,path)
 print(json.dumps(current,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
