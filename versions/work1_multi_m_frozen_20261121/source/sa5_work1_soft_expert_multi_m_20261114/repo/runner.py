"""Dispatch one isolated, sequential case with a shared worker pool."""
import json
import os
import subprocess
import sys
from hashlib import sha256

from pathlib import Path
from settings import GOALS, dump, read


def run_case(iid, m, seed, seconds, split, methods, checkpoint, out, collect=False):
    from settings import TRAIN_SECONDS
    assert split in ('fit', 'validation', 'test')
    assert not collect or (split == 'fit' and tuple(methods) == ('ours',) and seconds == TRAIN_SECONDS)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(iid=iid, m=m, seed=seed, seconds=seconds, split=split, methods=list(methods), mixed_objectives=collect,
                  checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    if (out/'COMPLETE.json').exists():
        assert read(out/'CASE.json') == config
        return [read(out/f'results/{method}.json') for method in methods]
    dump(out/'CASE.json', config)
    env = dict(os.environ, CASE_ROOT=str(out), CASE_IID=iid, CASE_SEED=str(seed),
               CASE_SECONDS=str(seconds), DATA_SPLIT=split, METHODS=json.dumps(methods),
               ACTIVE_OBJECTIVES=json.dumps(GOALS[m]), GATE_PATH=str(checkpoint),
               SESSION_ROLLOUT='1' if collect else '0', PYTHONDONTWRITEBYTECODE='1')
    with (out/'stdout.log').open('wb') as stdout, (out/'stderr.log').open('wb') as stderr:
        process = subprocess.run([sys.executable, '-B', '-X', 'utf8',
                                  str(Path(__file__).with_name('evaluate_case.py'))],
                                 env=env, stdout=stdout, stderr=stderr,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
    if process.returncode:
        raise RuntimeError(f'{out}\n' + (out/'stderr.log').read_text(encoding='utf-8')[-5000:])
    assert read(out/'COMPLETE.json')['passed']
    results = [read(out/f'results/{method}.json') for method in methods]
    assert all(r['physical_audit_passed'] and r['split'] == split and
               r['active_objectives'] == list(GOALS[2 if collect else m]) and r['iid'] == iid and
               r['budget_seconds'] == seconds and r['seed'] == seed and
               r['initial_population'] == results[0]['initial_population'] for r in results)
    return results
