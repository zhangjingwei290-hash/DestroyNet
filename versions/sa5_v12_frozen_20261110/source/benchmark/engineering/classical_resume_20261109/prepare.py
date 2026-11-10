from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

import psutil

E = Path(__file__).resolve().parent
R = E.parents[1]
sys.path.insert(0, str(R / 'repo'))
from audit import audit_result
from runner import plan, verify_manifest, write

psutil.Process().cpu_affinity([14, 15])
assert not (E / 'DRAIN_COMPLETE.json').exists()
assert not (R / 'COMPLETE.json').exists()
verify_manifest()
snapshots = ('FAILURE.json', 'process.json', 'STARTED.json', 'progress.json',
             'active_report.json', 'active_child_a.json', 'active_child_b.json', 'completed.json')
for name in ('process.json', 'active_report.json', 'active_child_a.json', 'active_child_b.json'):
    identity = json.loads((R / name).read_text())
    try:
        proc = psutil.Process(identity['pid'])
        assert abs(proc.create_time() - identity['created']) >= .01 or proc.cmdline() != identity['cmd'], identity
    except psutil.NoSuchProcess:
        pass

records = json.loads((R / 'completed.json').read_text())
assert len(records) == 1530
ref, = [x for x in records if (x['iid'], x['seed'], x['method']) == ('250-2-2', 20261105, 'ours_v12')]
source = Path(ref['path'])
assert source.is_relative_to(R / 'formal')
raw = source.read_bytes()
assert raw[5104089] == 32 and source.read_bytes() == raw
fixed = raw
decoded = json.loads(fixed)
assert json.dumps(decoded, indent=2).encode().replace(b'\n', b'\r\n') == fixed
restored = E / 'restored_250-2-2_20261105_ours_v12.json'
restored.write_bytes(fixed)
budget = plan()['budgets'][ref['iid']]
checked = audit_result(restored, ref['iid'], ref['seed'], budget, ref['method'])
boundary = json.loads((source.parents[1] / 'BOUNDARY_AUDIT.json').read_text())
assert boundary['passed'] and checked['initial_population'] == boundary['initial_population']
for name in snapshots:
    shutil.copy2(R / name, E / ('previous_' + name))
ref['path'] = str(restored)
write(E / 'RECOVERY.json', dict(original=str(source), restored=str(restored),
    original_sha256=hashlib.sha256(raw).hexdigest(), restored_sha256=hashlib.sha256(fixed).hexdigest(),
    byte_offset=5104089, observed_failed_read_byte=0, verified_reread_byte=32, canonical_serialization=True,
    physical_audit_passed=True, acceptance_audit_passed=True, retained_results=len(records), time=time.time()))
write(E / 'CONTINUATION_MANIFEST.json', dict(files=[
    dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for p in (E / 'coordinator_resume.py', E / 'launch_once.py', restored)]))
write(R / 'completed.json', records)
write(E / 'DRAIN_COMPLETE.json', dict(passed=True, completed=len(records), time=time.time()))
(R / 'FAILURE.json').unlink()
print('Recovery audited. 1530 records retained.', flush=True)
