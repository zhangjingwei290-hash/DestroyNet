"""Continue only VND report -> authorized random-q900; reuse immutable audited VND900."""
from campaign_common import ROOT,read,write,sha,check_lock,identity,paths,source_manifest_path
from coordinator import stage
import os,time,traceback,msvcrt,psutil
INCIDENT=ROOT/'engineering/report_dependency_vnd900_20261103'

def validate_seed(method,seed,plan):
 a=ROOT/'evaluation'/method/'audits'/f'seed_{seed}.json';audit=read(a)
 assert audit['passed'] and audit['runs']==45 and audit['method']==method and audit['seed']==seed
 assert {v['iid'] for v in audit['files']}==set(plan['test_ids'])
 if method=='vnd':
  preserved=read(INCIDENT/'VND900_BOUNDARIES.json');assert sha(a)==preserved['audit_sha256'][str(seed)]
  assert audit['audit_source_manifest_sha256']==read(INCIDENT/'PRESERVATION.json')['effective_before_sha256']
 else:assert audit['audit_source_manifest_sha256']==sha(source_manifest_path())
 marker=read(ROOT/'evaluation'/method/f'seed_{seed}_SEARCH_COMPLETE.json');assert marker['completed'] and marker['runs']==45
 for item in audit['files']:
  raw,compact=paths(method,item['iid'],seed);small=read(compact)
  assert raw.exists() and raw.stat().st_size==small['raw_bytes']
  assert small['raw_sha256']==item['raw_sha256'] and sha(compact)==item['compact_sha256']
 return audit

def main():
 psutil.Process().cpu_affinity([14,15]);folder=ROOT/'coordinator'
 lock=(folder/'queue.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 claimed=False
 try:
  check_lock();plan=read(ROOT/'plan.json');assert not (ROOT/'COMPLETE.json').exists()
  pre=read(INCIDENT/'REPAIR_PREFLIGHT.json');assert pre['passed'] and pre['source_manifest_sha256']==sha(source_manifest_path())
  assert plan['method_order']==['vnd','alns_random_q'] and len(plan['test_ids'])==45 and len(plan['search_seeds'])==20
  assert sum(validate_seed('vnd',seed,plan)['runs'] for seed in plan['search_seeds'])==900
  with (folder/'report_resume_claim.json').open('x',encoding='utf-8') as f:
   import json;json.dump(dict(**identity(),user_authorized=True,vnd_searches_reused=900,new_vnd_searches=0),f)
  claimed=True
  write(folder/'process.json',dict(**identity(),plan_sha256=sha(ROOT/'plan.json'),source_manifest_sha256=sha(source_manifest_path()),entrypoint='coordinator_report_resume.py',training_dispatched=False,reused_searches=900))
  # Original report failed before executing main: only its missing original dependency is restored.
  assert not (ROOT/'analysis/vnd/AUDIT.json').exists(),'Unexpected completed report boundary; preserve instead of overwrite'
  stage('report_vnd_dependency_resume',[str(ROOT/'analyze_completed.py'),'--through','vnd'])
  assert read(ROOT/'analysis/vnd/AUDIT.json')['passed']
  write(INCIDENT/'VND_REPORT_COMPLETE.json',dict(passed=True,raw_audited_runs=900,new_vnd_searches=0,report_sha256=sha(ROOT/'analysis/vnd/REPORT.md'),statistics_audit=read(ROOT/'analysis/vnd/AUDIT.json'),time=time.time()))
  ledger=[];method='alns_random_q';out=ROOT/'evaluation'/method
  for seed in plan['search_seeds']:
   check_lock();marker=out/f'seed_{seed}_SEARCH_COMPLETE.json';audit=out/'audits'/f'seed_{seed}.json'
   present=sum(int(r.exists())+int(c.exists()) for r,c in [paths(method,i,seed) for i in plan['test_ids']])
   if marker.exists():
    assert present==90;validate_seed(method,seed,plan);action='reuse_completed_audited'
   else:
    assert present==0 and not audit.exists(),'Partial seed boundary: preserve and stop, no blind restart'
    stage(f'{method}_seed{seed}',[str(ROOT/'run_variant.py'),'--method',method,'--seed',str(seed)])
    stage(f'audit_{method}_seed{seed}',[str(ROOT/'audit_seed.py'),'--method',method,'--seed',str(seed)])
    validate_seed(method,seed,plan);action='new_search_then_audit'
   ledger.append(dict(method=method,seed=seed,action=action,runs=45));write(folder/'report_resume_ledger.json',dict(vnd_reused=900,entries=ledger,updated=time.time()))
  assert sum(validate_seed(method,seed,plan)['runs'] for seed in plan['search_seeds'])==900
  write(out/'COMPLETE.json',dict(complete=True,runs=900,seeds=20,instances=45,all_seed_audits_passed=True,source_manifest_sha256=sha(source_manifest_path())))
  stage('report_'+method,[str(ROOT/'analyze_completed.py'),'--through',method]);assert read(ROOT/'analysis'/method/'AUDIT.json')['passed']
  check_lock();write(ROOT/'COMPLETE.json',dict(complete=True,new_vnd=900,new_random_q=900,no_training=True,all_raw_audits_passed=True,final_statistics_passed=True,source_manifest_sha256=sha(source_manifest_path()),original_source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),engineering_amendment='ENGINEERING_AMENDMENT.json',completed=time.time()))
  write(folder/'progress.json',dict(phase='complete',new_runs=1800,time=time.time()))
 except BaseException:
  if claimed:write(folder/'FAILURE.json',dict(**identity(),traceback=traceback.format_exc(),last_stage=read(folder/'progress.json'),source_manifest_sha256=sha(source_manifest_path())))
  raise
 finally:
  lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
if __name__=='__main__':main()
