"""Launch the authorized local priority queue independently of this terminal."""
from pathlib import Path
import os,sys,json,subprocess,time
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'repo'))
from runner import verify_manifest,identity,write
if __name__=='__main__':
 verify_manifest()
 receipt=R/'launch.json'
 if receipt.exists():raise RuntimeError('Formal launch already recorded; inspect the process before taking further action')
 env=dict(os.environ,SMOKE_ONLY='0',FORMAL_CONFIRMED='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0')
 for key in ('TRAIN_CAPTURE','SESSION_ROLLOUT','SEGMENTED','CASE_ROOT','CASE_IID','CASE_SECONDS','CASE_SEED','METHODS'):env.pop(key,None)
 with (R/'formal.stdout.log').open('ab') as out,(R/'formal.stderr.log').open('ab') as err:
  child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(R/'coordinator.py')],cwd=R,env=env,stdout=out,stderr=err,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP,close_fds=True)
  d=dict(**identity(child.pid),launcher_pid=os.getpid(),time=time.time(),priority=['ours_v12','alns','vnd'])
  write(receipt,d)
 print(json.dumps(d),flush=True)
