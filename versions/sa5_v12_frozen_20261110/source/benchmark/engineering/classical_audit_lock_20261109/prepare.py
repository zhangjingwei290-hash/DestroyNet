from pathlib import Path
import sys,json,shutil,hashlib,time
import psutil
E=Path(__file__).resolve().parent;R=E.parents[1]
sys.path.insert(0,str(R/'repo'))
from runner import write,verify_manifest,plan
from audit import audit_result
def read(p):return json.loads(p.read_text(encoding='utf8'))
assert not (E/'DRAIN_COMPLETE.json').exists() and not (R/'COMPLETE.json').exists()
verify_manifest()
for k in ('process','active_child_a','active_child_b','active_report'):
 d=read(R/f'{k}.json')
 try:
  p=psutil.Process(d['pid']);assert p.create_time()!=d['created'] or p.cmdline()!=d['cmd'],d
 except psutil.NoSuchProcess:pass
failure=read(R/'FAILURE.json')
assert 'WinError 32' in failure['error'] and 'INITIAL_AUDIT.json' in failure['error']
records=read(R/'completed.json');assert len(records)==1981
iid,seed='50-0-0',20261116
trial=R/'formal'/iid/str(seed)
budget=plan()['budgets'][iid]
initials=[audit_result(trial/m/'results'/f'{m}.json',iid,seed,budget,m)['initial_population'] for m in ('alns','vnd')]
assert initials[0]==initials[1]
for name in ('FAILURE','process','STARTED','progress','completed','active_child_a','active_child_b','active_report'):
 shutil.copy2(R/f'{name}.json',E/f'previous_{name}.json')
old=R/'engineering/classical_resume_20261109'
for item in read(old/'CONTINUATION_MANIFEST.json')['files']:
 assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
files=[E/'coordinator_resume.py',E/'launch_once.py',old/'restored_250-2-2_20261105_ours_v12.json']
write(E/'CONTINUATION_MANIFEST.json',dict(files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]))
write(E/'DRAIN_COMPLETE.json',dict(passed=True,completed=len(records),saved_unregistered=[[iid,seed,'alns']],time=time.time()))
(R/'FAILURE.json').unlink()
