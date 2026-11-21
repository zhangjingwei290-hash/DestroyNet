"""Dispatch missing methods for an isolated case with a shared worker pool."""
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from settings import GOALS, THREAD_ENV, dump, read


def run_case(iid, m, seed, seconds, split, methods, checkpoint, out, collect=False):
    from settings import TRAIN_SECONDS
    assert split in ('fit', 'validation', 'test')
    assert not collect or (split == 'fit' and tuple(methods) in (('ours',), ('dr_alns',)) and seconds == TRAIN_SECONDS)
    out.mkdir(parents=True, exist_ok=True)
    case_path = out/'CASE.json'
    complete_path = out/'COMPLETE.json'
    results_dir = out/'results'
    results_dir.mkdir(exist_ok=True)
    active = list(GOALS[2 if collect else m])
    config = dict(iid=iid, m=m, seed=seed, seconds=seconds, split=split, methods=list(methods),
                  mixed_objectives=collect, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest())
    previous = read(case_path) if case_path.exists() else {}
    results = {}

    def check_result(method, result):
        if not (result['method'] == method and result['physical_audit_passed'] and result['split'] == split
                and result['active_objectives'] == active and result['iid'] == iid
                and result['budget_seconds'] == seconds and result['seed'] == seed):
            raise ValueError(f'Case result failed metadata or physical audit: {out} / {method}')
        if results and result['initial_population'] != next(iter(results.values()))['initial_population']:
            raise ValueError(f'Initial population mismatch: {out} / {method}')

    for method in methods:
        path = results_dir/f'{method}.json'
        if not path.exists():
            continue
        if method not in ('single_dpr', 'nsga3_alns'):
            if previous.get('checkpoint_sha256') != config['checkpoint_sha256']:
                continue
            if collect and not (out/'session_rollout.pt').exists():
                continue
        result = read(path)
        check_result(method, result)
        results[method] = result

    missing = [method for method in methods if method not in results]
    if missing:
        complete_path.unlink(missing_ok=True)
        with TemporaryDirectory(prefix='pending_', dir=out) as directory:
            pending = Path(directory)
            env = dict(os.environ, CASE_ROOT=str(pending), CASE_IID=iid, CASE_SEED=str(seed),
                       CASE_SECONDS=str(seconds), DATA_SPLIT=split, METHODS=json.dumps(missing),
                       ACTIVE_OBJECTIVES=json.dumps(GOALS[m]), GATE_PATH=str(checkpoint),
                       SESSION_ROLLOUT='1' if collect else '0', PYTHONDONTWRITEBYTECODE='1')
            env.update(THREAD_ENV)
            with (out/'stdout.log').open('wb') as stdout, (out/'stderr.log').open('wb') as stderr:
                process = subprocess.run([sys.executable, '-B', '-X', 'utf8',
                                          str(Path(__file__).with_name('evaluate_case.py'))],
                                         env=env, stdout=stdout, stderr=stderr,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
            if not process.returncode:
                receipt = read(pending/'COMPLETE.json')
                assert receipt['passed'] and receipt['searches'] == len(missing)
            produced = [method for method in missing if (pending/f'results/{method}.json').exists()]
            for method in produced:
                result = read(pending/f'results/{method}.json')
                check_result(method, result)
                results[method] = result
            if collect and produced:
                (pending/'session_rollout.pt').replace(out/'session_rollout.pt')
            for method in produced:
                (pending/f'results/{method}.json').replace(results_dir/f'{method}.json')
            if process.returncode:
                raise RuntimeError(f'{out}\n' + (out/'stderr.log').read_text(encoding='utf-8')[-5000:])
            assert produced == missing

    if missing or previous != config or not complete_path.exists():
        dump(case_path, config)
        dump(complete_path, dict(passed=True, searches=len(results), physical_audit=True,
                                 common_initial_population=True, active_objectives=active))
    return [results[method] for method in methods]
