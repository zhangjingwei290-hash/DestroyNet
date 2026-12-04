"""User-authorized audited continuation; never dispatch completed searches."""
from campaign_common import ROOT,read,write,sha,check_lock,identity,paths,source_manifest_path
from coordinator import stage
import os,time,traceback,msvcrt
import psutil

INCIDENT=ROOT/'engineering/audit_vnd_seed20261025_20261102T091211Z'

def validate_completed_seed(method,seed,plan):
 audit=read(ROOT/'evaluation'/method/'audits'/f'seed_{seed}.json')
 assert audit['passed'] and audit['runs']==45 and audit['method']==method and audit['seed']==seed
 assert audit['audit_source_manifest_sha256']==sha(source_manifest_path())
 assert {x['iid'] for x in audit['files']}==set(plan['test_ids'])
 for item in audit['files']:
  raw,compact=paths(method,item['iid'],seed)
  small=read(compact)
  assert raw.exists() and raw.stat().st_size==small['raw_bytes']
  assert small['raw_sha256']==item['raw_sha256'] and sha(compact)==item['compact_sha256']
 return audit

def main():
 psutil.Process().cpu_affinity([14,15]);folder=ROOT/'coordinator'
 lock=(folder/'queue.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
 msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 claimed=False
 try:
  check_lock();plan=read(ROOT/'plan.json');assert not (ROOT/'COMPLETE.json').exists()
  assert read(ROOT/'PREFLIGHT.json')['passed']
  repaired=read(INCIDENT/'REVALIDATED.json');assert repaired['passed'] and repaired['formal_runs']==90
  assert repaired['source_manifest_sha256']==sha(source_manifest_path())
  for method in plan['method_order']:
   assert read(ROOT/'technical_smoke'/method/'audits/seed_20261022.json')['passed']
  for seed in plan['search_seeds'][:2]:
   validate_completed_seed('vnd',seed,plan)
   assert sha(ROOT/'evaluation/vnd/audits'/f'seed_{seed}.json')==repaired['audit_sha256'][str(seed)]
  with (folder/'resume_claim.json').open('x',encoding='utf-8') as f:
   import json
   json.dump(dict(**identity(),user_authorized=True,completed_searches_reused=90),f)
  claimed=True
  write(folder/'process.json',dict(**identity(),plan_sha256=sha(ROOT/'plan.json'),source_manifest_sha256=sha(source_manifest_path()),entrypoint='coordinator_resume.py',training_dispatched=False,reused_searches=90))
  ledger=[]
  for method in plan['method_order']:
   for seed in plan['search_seeds']:
    check_lock();out=ROOT/'evaluation'/method
    marker=out/f'seed_{seed}_SEARCH_COMPLETE.json';audit=out/'audits'/f'seed_{seed}.json'
    existing=[paths(method,iid,seed) for iid in plan['test_ids']]
    present=sum(int(raw.exists())+int(compact.exists()) for raw,compact in existing)
    if marker.exists():
     done=read(marker);assert done['completed'] and done['runs']==45 and present==90
     if not audit.exists():stage(f'resume_audit_{method}_seed{seed}',[str(ROOT/'audit_seed.py'),'--method',method,'--seed',str(seed)])
     validate_completed_seed(method,seed,plan)
     ledger.append(dict(method=method,seed=seed,action='reused_completed_and_audited',runs=45))
    else:
     assert present==0 and not audit.exists(),'Partial or ambiguous seed: preserve, do not overwrite or blindly restart'
     stage(f'{method}_seed{seed}',[str(ROOT/'run_variant.py'),'--method',method,'--seed',str(seed)])
     stage(f'audit_{method}_seed{seed}',[str(ROOT/'audit_seed.py'),'--method',method,'--seed',str(seed)])
     validate_completed_seed(method,seed,plan)
     ledger.append(dict(method=method,seed=seed,action='new_search_then_audit',runs=45))
    write(folder/'resume_ledger.json',dict(entries=ledger,updated=time.time(),completed_searches_reused=90))
   assert sum(validate_completed_seed(method,s,plan)['runs'] for s in plan['search_seeds'])==900
   write(out/'COMPLETE.json',dict(complete=True,runs=900,seeds=20,instances=45,all_seed_audits_passed=True,source_manifest_sha256=sha(source_manifest_path())))
   stage('report_'+method,[str(ROOT/'analyze_completed.py'),'--through',method])
   assert read(ROOT/'analysis'/method/'AUDIT.json')['passed']
  check_lock()
  write(ROOT/'COMPLETE.json',dict(complete=True,new_vnd=900,new_random_q=900,no_training=True,all_raw_audits_passed=True,final_statistics_passed=True,source_manifest_sha256=sha(source_manifest_path()),original_source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),engineering_amendment='ENGINEERING_AMENDMENT.json',completed=time.time()))
  write(folder/'progress.json',dict(phase='complete',new_runs=1800,time=time.time()))
 except BaseException:
  if claimed:write(folder/'FAILURE.json',dict(**identity(),traceback=traceback.format_exc(),last_stage=read(folder/'progress.json'),source_manifest_sha256=sha(source_manifest_path())))
  raise
 finally:
  lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

if __name__=='__main__':main()
