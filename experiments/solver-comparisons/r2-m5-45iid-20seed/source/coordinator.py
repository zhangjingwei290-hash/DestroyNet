"""Authorized sequential queue; stops and preserves evidence on any failure."""
from campaign_common import ROOT,read,write,sha,check_lock,identity
import os,sys,time,subprocess,traceback
import psutil,msvcrt

def stage(name,args):
 folder=ROOT/'coordinator';folder.mkdir(exist_ok=True)
 with (folder/(name+'_stdout.log')).open('ab') as out,(folder/(name+'_stderr.log')).open('ab') as err:
  p=subprocess.Popen([sys.executable,'-B','-X','utf8',*args],cwd=ROOT,stdout=out,stderr=err,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
  child=psutil.Process(p.pid);receipt=dict(pid=p.pid,created=child.create_time(),cmd=child.cmdline(),ppid=child.ppid(),stage=name,launched=time.time());write(folder/'active_child.json',receipt)
  while p.poll() is None:
   child=psutil.Process(receipt['pid']);assert abs(child.create_time()-receipt['created'])<.01 and child.ppid()==os.getpid()
   write(folder/'progress.json',dict(phase=name,pid=os.getpid(),child=receipt,elapsed=time.time()-receipt['launched'],updated=time.time()));time.sleep(10)
  if p.returncode:raise RuntimeError(f'{name} failed exit={p.returncode}; preserve logs, no automatic restart')

def main():
 psutil.Process().cpu_affinity([14,15]);folder=ROOT/'coordinator';folder.mkdir(exist_ok=True);lock=(folder/'queue.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 try:
  if (folder/'process.json').exists():raise RuntimeError('Existing coordinator identity; explicit audited resume required')
  check_lock();plan=read(ROOT/'plan.json');assert read(ROOT/'PREFLIGHT.json')['passed']
  for method in plan['method_order']:assert read(ROOT/'technical_smoke'/method/'audits/seed_20261022.json')['passed']
  write(folder/'process.json',dict(**identity(),plan_sha256=sha(ROOT/'plan.json'),training_dispatched=False))
  for method in plan['method_order']:
   for seed in plan['search_seeds']:
    check_lock();stage(f'{method}_seed{seed}',[str(ROOT/'run_variant.py'),'--method',method,'--seed',str(seed)])
    stage(f'audit_{method}_seed{seed}',[str(ROOT/'audit_seed.py'),'--method',method,'--seed',str(seed)])
   assert sum(read(ROOT/'evaluation'/method/'audits'/f'seed_{s}.json')['runs'] for s in plan['search_seeds'])==900
   write(ROOT/'evaluation'/method/'COMPLETE.json',dict(complete=True,runs=900,seeds=20,instances=45,all_seed_audits_passed=True))
   stage('report_'+method,[str(ROOT/'analyze_completed.py'),'--through',method])
  check_lock();assert read(ROOT/'analysis/alns_random_q/AUDIT.json')['passed']
  write(ROOT/'COMPLETE.json',dict(complete=True,new_vnd=900,new_random_q=900,no_training=True,all_raw_audits_passed=True,final_statistics_passed=True,source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),completed=time.time()))
  write(folder/'progress.json',dict(phase='complete',new_runs=1800,time=time.time()))
 except BaseException:
  write(folder/'FAILURE.json',dict(**identity(),traceback=traceback.format_exc(),last_stage=read(folder/'progress.json') if (folder/'progress.json').exists() else None,source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json')));raise
 finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
if __name__=='__main__':main()
