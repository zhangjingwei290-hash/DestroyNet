"""Launch the authorized boundary continuation once."""
from pathlib import Path
import os,sys,json,subprocess,time
E=Path(__file__).resolve().parent;R=E.parents[1]
sys.path.insert(0,str(R/'repo'))
from runner import identity,write,verify_manifest
from coordinator_neural_first import verify_continuation
if __name__=='__main__':
 verify_manifest();verify_continuation();assert json.loads((E/'DRAIN_COMPLETE.json').read_text())['passed']
 if (E/'launch.json').exists():raise RuntimeError('Continuation already launched; inspect current identity')
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0')
 for k in ('TRAIN_CAPTURE','SESSION_ROLLOUT','SEGMENTED','CASE_ROOT','CASE_IID','CASE_SECONDS','CASE_SEED','METHODS','OWNER_PID','OWNER_CREATED','PARENT_AFFINITY','WORKER_CPUS'):env.pop(k,None)
 with (E/'stdout.log').open('ab') as out,(E/'stderr.log').open('ab') as err:
  child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(E/'coordinator_neural_first.py')],cwd=R,env=env,stdout=out,stderr=err,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP,close_fds=True)
  receipt=dict(**identity(child.pid),time=time.time());write(E/'launch.json',receipt)
 print(json.dumps(receipt),flush=True)
