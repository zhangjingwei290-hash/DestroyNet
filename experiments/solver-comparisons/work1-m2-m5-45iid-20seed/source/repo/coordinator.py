"""Two-stage coordinator: Stage 1 Ours (2-lane symmetric) -> Stage 2 5 baselines (4-lane symmetric)."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from reports import cross_summary, report_dimension
from settings import (
    ALL_METHODS, BUDGETS, DR_ALNS_CHECKPOINT, DR_ALNS_SHA256,
    FOUR_LANE_SPEC, GOALS, M_ORDER, OURS_CHECKPOINT, OURS_SHA256,
    ROOT, TEST_IDS, TEST_SEEDS, THREAD_ENV, TWO_LANE_SPEC, dump, read,
)

BASELINE_METHODS = ('alns_t', 'dr_alns', 'alns', 'nsga2', 'moead_ma')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def result_path(m, iid, seed, method):
    return ROOT / 'runs' / f'm{m}' / iid / f'seed_{seed}' / 'results' / f'{method}.json'


def is_done(m, iid, seed, method):
    p = result_path(m, iid, seed, method)
    if not p.exists():
        return False
    try:
        d = read(p)
        return bool(d.get('physical_audit_passed')) and d.get('method') == method
    except Exception:
        return False


def completed_seeds_for_m(m):
    done_seeds = []
    for seed in TEST_SEEDS:
        ok = True
        for iid in TEST_IDS:
            for method in ALL_METHODS:
                if not is_done(m, iid, seed, method):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            done_seeds.append(seed)
    return done_seeds


def refresh_reports():
    completed = {}
    for m in (2, 3, 4, 5):
        seeds = completed_seeds_for_m(m)
        if not seeds:
            continue
        rows = []
        for seed in seeds:
            for iid in TEST_IDS:
                for method in ALL_METHODS:
                    rows.append(read(result_path(m, iid, seed, method)))
        out = ROOT / 'analysis' / 'by_m' / f'M{m}'
        completed[m] = report_dimension(rows, out, m)
    if completed:
        counts = ', '.join(f'M={m}:{completed[m]["macro"][0]["seeds"]}seeds' for m in sorted(completed))
        cross_summary(ROOT / 'analysis', completed, f'45实例 × 表3短预算 ({counts})')
    return {m: completed[m]['macro'][0]['seeds'] for m in completed}


def run_stage(stage_name, tasks_by_wave, lane_specs, total_runs, state, refresh_after_wave=False):
    lane_queue = queue.Queue()
    for spec in lane_specs:
        lane_queue.put(spec)
    lock = state['lock']
    active_map = {}

    def write_progress(extra=None):
        elapsed = time.perf_counter() - state['started_wall']
        session_done = state['session_done']
        done_count = state['done_count']
        rate = session_done / elapsed if elapsed > 1 and session_done > 0 else 0.0
        rem = total_runs - done_count
        eta_hours = (rem / rate / 3600.0) if rate > 0 else None
        payload = dict(
            pid=os.getpid(),
            stage=stage_name,
            lanes=len(lane_specs),
            done=done_count,
            total=total_runs,
            percent=round(100.0 * done_count / total_runs, 2),
            session_done=session_done,
            elapsed_hours=round(elapsed / 3600.0, 3),
            eta_hours=None if eta_hours is None else round(eta_hours, 2),
            active_lanes=dict(active_map),
            completed_seeds_by_m=state.get('completed_seeds_by_m', {}),
            updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        )
        if extra:
            payload.update(extra)
        dump(ROOT / 'progress.json', payload)

    def execute_task(task):
        seed, m, iid, method = task
        spec = lane_queue.get()
        try:
            case_root = ROOT / 'runs' / f'm{m}' / iid / f'seed_{seed}'
            with lock:
                active_map[str(spec['lane'])] = f'M={m} {iid} s={seed} {method}'
                write_progress()
            env = os.environ.copy()
            env.update(THREAD_ENV)
            env.update(
                CASE_ROOT=str(case_root),
                CASE_IID=iid,
                CASE_SEED=str(seed),
                CASE_SECONDS=str(BUDGETS[iid]),
                ACTIVE_OBJECTIVES=json.dumps(list(GOALS[m])),
                METHODS=json.dumps([method]),
                OURS_GATE_PATH=str(OURS_CHECKPOINT),
                DR_GATE_PATH=str(DR_ALNS_CHECKPOINT),
                PARENT_AFFINITY=json.dumps(spec['parent']),
                WORKER_CPUS=json.dumps(spec['workers']),
                WORKER_PROCS=str(spec['worker_procs']),
            )
            proc = subprocess.run(
                [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).with_name('evaluate_case.py'))],
                env=env, capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f'Task failed {task}: {proc.stderr[-1200:]}')
            assert is_done(m, iid, seed, method), f'Output missing or failed audit: {task}'
            with lock:
                state['done_count'] += 1
                state['session_done'] += 1
                active_map.pop(str(spec['lane']), None)
                write_progress()
        except BaseException as exc:
            with lock:
                state['errors'].append(dict(stage=stage_name, task=task, error=str(exc)))
                active_map.pop(str(spec['lane']), None)
                dump(ROOT / 'ERRORS.json', state['errors'])
            raise
        finally:
            lane_queue.put(spec)

    with ThreadPoolExecutor(max_workers=len(lane_specs)) as pool:
        for label, wave in tasks_by_wave:
            pending_wave = [t for t in wave if not is_done(t[1], t[2], t[0], t[3])]
            if pending_wave:
                print(f'=== [{stage_name}] {label}: {len(pending_wave)} tasks ({len(lane_specs)} lanes) ===', flush=True)
                futs = [pool.submit(execute_task, t) for t in pending_wave]
                for f in futs:
                    f.result()
                if refresh_after_wave:
                    seed_counts = refresh_reports()
                    with lock:
                        state['completed_seeds_by_m'] = seed_counts
                        write_progress()
                    print(f'Reports refreshed after {label}: {seed_counts}', flush=True)


def main():
    assert sha256(OURS_CHECKPOINT) == OURS_SHA256, 'OURS checkpoint SHA256 mismatch'
    assert sha256(DR_ALNS_CHECKPOINT) == DR_ALNS_SHA256, 'DR-ALNS checkpoint SHA256 mismatch'

    total_runs = len(TEST_SEEDS) * len(M_ORDER) * len(TEST_IDS) * len(ALL_METHODS)
    done_count = sum(
        1
        for seed in TEST_SEEDS
        for m in M_ORDER
        for iid in TEST_IDS
        for method in ALL_METHODS
        if is_done(m, iid, seed, method)
    )
    print(f'Coordinator starting: {done_count}/{total_runs} already done.', flush=True)

    state = dict(
        lock=threading.Lock(),
        started_wall=time.perf_counter(),
        done_count=done_count,
        session_done=0,
        errors=[],
        completed_seeds_by_m={},
    )

    # Stage 1: Ours only, 2-lane symmetric (4 physical cores per lane) across all 20 seeds x M={5,2,3,4} x 45 IIDs
    stage1_waves = [
        (f'seed={seed} M={m}', [(seed, m, iid, 'ours') for iid in TEST_IDS])
        for seed in TEST_SEEDS
        for m in M_ORDER
    ]
    run_stage('stage1_ours_2lane', stage1_waves, TWO_LANE_SPEC, total_runs, state, refresh_after_wave=False)

    # Stage 2: 5 baselines, 4-lane symmetric (2 physical cores per lane), seed-progressive with live reports
    stage2_waves = [
        (f'seed={seed} M={m}', [(seed, m, iid, method) for iid in TEST_IDS for method in BASELINE_METHODS])
        for seed in TEST_SEEDS
        for m in M_ORDER
    ]
    run_stage('stage2_baselines_4lane', stage2_waves, FOUR_LANE_SPEC, total_runs, state, refresh_after_wave=True)

    final_counts = refresh_reports()
    dump(ROOT / 'COMPLETE.json', dict(
        passed=True,
        total_runs=total_runs,
        completed_seeds_by_m=final_counts,
        elapsed_hours=round((time.perf_counter() - state['started_wall']) / 3600.0, 3),
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S'),
    ))
    print('ALL 21,600 RUNS COMPLETED!', flush=True)


if __name__ == '__main__':
    main()
