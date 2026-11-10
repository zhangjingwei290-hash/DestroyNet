"""Seed-major formal dispatch and completion gate for the technical smoke."""
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil

R = Path(__file__).resolve().parent
F = Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')
M = R.parent / 'sa5_full45_20seed_v12_alns_vnd_20261107'
PREDECESSOR = R.parent / 'sa5_cai2026_full45_20seed_v12_alns_vnd_20261108'
sys.path.insert(0, str(R / 'repo'))
from variants import METHODS
from audit import audit_result

def read(path):
    return path.read_text(encoding='utf8')

def load(path):
    return json.loads(read(path))

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf8')
    tmp.replace(path)

def idle(root):
    for name in ('process', 'active_child_a', 'active_child_b', 'active_report'):
        path = root / (name + '.json')
        if not path.exists():
            continue
        d = load(path)
        try:
            p = psutil.Process(d['pid'])
            if abs(p.create_time()-d['created']) < .01 and p.cmdline() == d['cmd']:
                return False
        except psutil.NoSuchProcess:
            pass
    return True

def predecessor_complete():
    done = PREDECESSOR / 'COMPLETE.json'
    audit = PREDECESSOR / 'analysis/AUDIT.json'
    return (done.is_file() and audit.is_file()
            and load(done).get('passed') and load(done).get('completed') == 2700
            and load(audit).get('passed') and load(audit).get('runs') == 2700
            and idle(PREDECESSOR) and idle(M))

def plan():
    p = load(F / 'evaluation_source/plan.json')
    m = load(M / 'plan.json')
    budgets = load(F / 'evaluation_source/eval_config.json')['solve_seconds_by_instance']
    assert p['test_ids'] == m['test_ids'] and p['search_seeds'] == m['search_seeds']
    assert budgets == m['budgets'] and len(budgets) == 45
    return p['test_ids'], p['search_seeds'], budgets, m['gate']

def run(iid, seed, budget, methods, case, initial=None):
    case.mkdir(parents=True, exist_ok=True)
    missing = [m for m in methods if not (case/'results'/f'{m}.json').exists()]
    if missing:
        _, _, _, gate = plan()
        env = dict(os.environ, CASE_ROOT=str(case), CASE_IID=iid, CASE_SEED=str(seed),
                   CASE_SECONDS=str(budget), METHODS=json.dumps(missing), METHOD_WEIGHTS='{}',
                   STAGE_MANIFEST=str(R/'SOURCE_MANIFEST.json'), CHECKPOINT_ROOT=str(F/'checkpoints'),
                   DATA_SPLIT='test', GATE_PATH=gate, PYTHONDONTWRITEBYTECODE='1')
        for key in ('SESSION_ROLLOUT', 'TRAIN_CAPTURE', 'SEGMENTED', 'INITIAL_REFERENCE'):
            env.pop(key, None)
        if initial is not None:
            write(case/'initial_reference.json', initial)
            env['INITIAL_REFERENCE'] = str(case/'initial_reference.json')
        with (case/'stdout.log').open('ab') as out, (case/'stderr.log').open('ab') as err:
            subprocess.run([sys.executable, '-B', '-X', 'utf8', str(R/'repo/evaluate_case.py')],
                           cwd=R, env=env, stdout=out, stderr=err,
                           creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    records = []
    for method in methods:
        path = case/'results'/f'{method}.json'
        d = audit_result(path, iid, seed, budget, method)
        if initial is None:
            initial = d['initial_population']
        assert d['initial_population'] == initial
        records.append(dict(iid=iid, seed=seed, method=method, path=str(path)))
    return records

def archived_full(iid, seed, budget, archived):
    paths = [M/'results'/f'ours_v12_{iid}_seed{seed}.json',
             archived.get((iid,seed)), M/'formal'/iid/str(seed)/'ours_v12/results/ours_v12.json']
    for path in paths:
        if path is not None and path.is_file():
            assert path.resolve().is_relative_to(M.resolve())
            d = audit_result(path, iid, seed, budget, 'ours_v12')
            return dict(iid=iid, seed=seed, method='ours_v12', path=str(path), reused=True), d['initial_population']
    return None, None

def formal():
    from reports import aggregate
    assert os.environ.get('FORMAL_CONFIRMED') == '1', 'Explicit stage 2 authorization required'
    assert predecessor_complete(), 'Predecessor results must pass audit and release resources'
    assert load(R/'SMOKE.json')['passed']
    ids, seeds, budgets, _ = plan()
    count = int(os.environ.get('TARGET_SEEDS', '3'))
    assert 1 <= count <= len(seeds)
    archived = {(x['iid'],x['seed']):Path(x['path']) for x in load(M/'completed.json') if x['method']=='ours_v12'}
    records = []
    with (R/'formal.lock').open('x',encoding='utf8') as lock:
        lock.write(str(os.getpid()))
    try:
        for seed in seeds[:count]:
            for iid in ids:
                full, initial = archived_full(iid, seed, budgets[iid], archived)
                case = R/'formal'/str(seed)/iid
                if full is not None:
                    records.append(full)
                records.extend(run(iid, seed, budgets[iid], METHODS[1:] if full else METHODS, case, initial))
                write(R/'completed.json', records)
            aggregate(records, R/'analysis')
    finally:
        (R/'formal.lock').unlink()

if __name__ == '__main__':
    formal()
