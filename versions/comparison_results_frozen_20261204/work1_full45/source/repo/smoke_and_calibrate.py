"""Smoke test (all 6 methods, M=2 & M=5) + 4-lane vs 1-lane throughput/quality calibration."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from reports import report_dimension
from settings import (
    ALL_METHODS, BUDGETS, DR_ALNS_CHECKPOINT, DR_ALNS_SHA256,
    FOUR_LANE_SPEC, GOALS, OURS_CHECKPOINT, OURS_SHA256, ROOT, THREAD_ENV, dump, read,
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run_one(case_root, iid, m, seed, method, seconds, lane_spec):
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env.update(
        CASE_ROOT=str(case_root),
        CASE_IID=iid,
        CASE_SEED=str(seed),
        CASE_SECONDS=str(seconds),
        ACTIVE_OBJECTIVES=json.dumps(list(GOALS[m])),
        METHODS=json.dumps([method]),
        OURS_GATE_PATH=str(OURS_CHECKPOINT),
        DR_GATE_PATH=str(DR_ALNS_CHECKPOINT),
        PARENT_AFFINITY=json.dumps(lane_spec['parent']),
        WORKER_CPUS=json.dumps(lane_spec['workers']),
        WORKER_PROCS=str(lane_spec['worker_procs']),
    )
    proc = subprocess.run(
        [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).with_name('evaluate_case.py'))],
        env=env, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'Failed {method} {iid} M={m}: {proc.stderr[-1000:]}')
    return read(Path(case_root) / 'results' / f'{method}.json')


def main():
    assert sha256(OURS_CHECKPOINT) == OURS_SHA256, 'OURS checkpoint SHA256 mismatch'
    assert sha256(DR_ALNS_CHECKPOINT) == DR_ALNS_SHA256, 'DR-ALNS checkpoint SHA256 mismatch'
    print('Checkpoints SHA256 verified.', flush=True)

    # Phase A: Smoke test all 6 methods on 50-0-0, 150-0-0, 250-0-0 for M=2 and M=5 (8s each) in 4 lanes
    smoke_root = ROOT / 'smoke'
    smoke_tasks = []
    for m in (2, 5):
        for iid in ('50-0-0', '150-0-0', '250-0-0'):
            for method in ALL_METHODS:
                smoke_tasks.append((m, iid, 20261104, method))

    print(f'Phase A: Running {len(smoke_tasks)} smoke tasks (8s each) across 4 symmetric lanes...', flush=True)
    t0 = time.perf_counter()
    results_by_m = {2: [], 5: []}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = []
        for idx, (m, iid, seed, method) in enumerate(smoke_tasks):
            lane = FOUR_LANE_SPEC[idx % 4]
            croot = smoke_root / f'm{m}' / iid / f'seed_{seed}'
            futs.append((m, pool.submit(run_one, croot, iid, m, seed, method, 8.0, lane)))
        for m, fut in futs:
            results_by_m[m].append(fut.result())
    for m in (2, 5):
        report_dimension(results_by_m[m], smoke_root / f'report_m{m}', m)
    print(f'Phase A PASSED in {time.perf_counter() - t0:.1f}s!', flush=True)

    # Phase B: Calibration on M=5 (50-0-0, 150-0-0, 250-0-0) at full Table 3 budget
    # Compare 4-lane concurrent load (ours, dr_alns, alns, alns_t running simultaneously!)
    # vs solo 1-lane ours (exact previous 6-worker-thread config).
    cal_root = ROOT / 'calibration'
    cal_iids = ('50-0-0', '150-0-0', '250-0-0')
    cal_methods = ('ours', 'dr_alns', 'alns', 'alns_t')
    print('Phase B: Running 4-lane concurrent calibration on M=5 (Table 3 budget)...', flush=True)
    t1 = time.perf_counter()
    four_lane_res = []
    for iid in cal_iids:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    run_one, cal_root / 'four_lane' / iid, iid, 5, 20261104,
                    method, BUDGETS[iid], FOUR_LANE_SPEC[lane_idx],
                )
                for lane_idx, method in enumerate(cal_methods)
            ]
            for f in futs:
                four_lane_res.append(f.result())
    print(f'4-lane calibration finished in {time.perf_counter() - t1:.1f}s.', flush=True)

    solo_spec = {'lane': 0, 'parent': [6, 7], 'workers': [8, 9, 10, 11, 12, 13], 'worker_procs': 16}
    print('Phase B: Running solo 1-lane Ours reference on M=5 (Table 3 budget)...', flush=True)
    t2 = time.perf_counter()
    solo_res = []
    for iid in cal_iids:
        r = run_one(cal_root / 'solo_ours' / iid, iid, 5, 20261104, 'ours', BUDGETS[iid], solo_spec)
        r['method'] = 'ours_solo'
        solo_res.append(r)
    print(f'Solo Ours reference finished in {time.perf_counter() - t2:.1f}s.', flush=True)

    combined = four_lane_res + solo_res
    cal_summary = report_dimension(combined, cal_root / 'report_m5', 5, methods=('ours', 'ours_solo', 'dr_alns', 'alns', 'alns_t'))
    dump(ROOT / 'SMOKE_CALIBRATION.json', dict(
        passed=True,
        smoke_seconds=round(t1 - t0, 2),
        calibration_macro=cal_summary['macro'],
    ))
    print('\n=== CALIBRATION M=5 SUMMARY (Table 3 budget: 50-0-0, 150-0-0, 250-0-0) ===', flush=True)
    for r in cal_summary['macro']:
        print(
            f"{r['method']:10s} | HV={r['merged_hv']:.6f} | IGD+={r['merged_igd_plus']:.6f} | "
            f"batches={r['batches']:.1f} | attempts={r['attempts']:.1f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
