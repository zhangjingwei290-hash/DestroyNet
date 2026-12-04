"""Shared multi-objective solver host: Ours, DR-ALNS, ALNS, ALNS-T, NSGA-II, MOEA/D-MA."""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

from pathlib import Path
import copy
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import psutil

from settings import ALNS_T_PARAMS, F, GOALS, SOURCE, dump

sys.path.extend((str(SOURCE / 'stage2_repo'), str(SOURCE)))
O = Path(os.environ['CASE_ROOT'])
O.mkdir(parents=True, exist_ok=True)


class Pool:
    def __init__(self, cfg):
        from solver.data import project_api
        self.api = project_api(F / 'physical')
        self.cache = {}
        self.split = os.environ.get('DATA_SPLIT', 'test')
        self.boxes = (
            json.loads((F / 'data/FIT_MANIFEST.json').read_text())['boxes']
            if self.split == 'fit'
            else json.loads((F / 'evaluation_source/boxes.json').read_text())
        )

    def load(self, iid):
        from solver.config import q_values
        if iid not in self.cache:
            row = json.loads((F / f'data/{self.split}/{iid}.json').read_text())
            inst = self.api.instance(row)
            if iid not in self.boxes:
                from data_contract import physical_box
                self.boxes[iid] = physical_box(inst)
            self.cache[iid] = (inst, row, self.boxes[iid], q_values(row['n_customers']))
        return self.cache[iid]


WORK = None


def write(name, d):
    dump(O / name, d)


def worker_init(q, barrier):
    global WORK
    affinity = q.get()
    psutil.Process().cpu_affinity(affinity)
    from solver.data import project_api
    WORK = (project_api(F / 'physical'), {}, barrier)


def ready(_):
    WORK[2].wait(timeout=90)
    return os.getpid()


def repair_job(t):
    api, cache, _ = WORK
    split = os.environ.get('DATA_SPLIT', 'test')
    if t['iid'] not in cache:
        cache[t['iid']] = api.instance(json.loads((F / f"data/{split}/{t['iid']}.json").read_text()))
    from solver.repair import repair
    started = time.perf_counter()
    r = repair(
        cache[t['iid']], t['routes'], t['removed'], t['repair'],
        t['weight'], t['scalar_context'], t['seed'], t['deadline'],
    )
    finished = time.perf_counter()
    return dict(result=r, direction=t['k'], pid=os.getpid(), started=started, finished=finished)


def physical(row, sol):
    routes = sol['routes']
    n = row['n_customers']
    assert sorted(c for r in routes for c in r) == list(range(1, n + 1)) and all(routes)
    f = [len(routes), 0.0, 0.0, 0.0, 0.0]
    for route in routes:
        assert sum(row['customer_demands'][c - 1] for c in route) <= row['vehicle_capacity'] + 1e-8
        t = 0.0
        p = 0
        for c in route:
            t += row['duration_matrix'][p][c]
            f[1] += row['distance_matrix'][p][c]
            lo, hi = row['customer_time_windows'][c - 1]
            assert t <= hi + row['max_delay'] + 1e-6
            f[3] += max(0.0, lo - t)
            f[4] += max(0.0, t - hi)
            t = max(t, lo) + row['customer_service_times'][c - 1]
            p = c
        t += row['duration_matrix'][p][0]
        f[1] += row['distance_matrix'][p][0]
        assert t <= row['depot_time_window'][1] + 1e-6
        f[2] = max(f[2], t)
    assert all(abs(a - b) <= 1e-6 for a, b in zip(f, sol['objectives']))


def warm_worker(iid):
    api, cache, barrier = WORK
    split = os.environ.get('DATA_SPLIT', 'test')
    cache[iid] = api.instance(json.loads((F / f'data/{split}/{iid}.json').read_text()))
    from solver.repair import repair  # noqa: F401
    methods = json.loads(os.environ['METHODS'])
    if 'moead_ma' in methods or 'nsga2' in methods:
        from vnd_runtime import warm
        warm(iid)
    barrier.wait(timeout=90)
    return os.getpid()


def main():
    from run import load_config
    from alns_t import SelectedAdaptive
    from dra import MultiObjectiveSearch
    from moead_ma import collect_ma
    from nsga2 import NSGA2Search, nsga2_mutate_job
    from objective_space import dynamic_coordinates, dynamic_score, union
    from opportunity import OpportunityEMA
    from session_contract import Session, calibrated_temperature
    from solver.config import REPAIRERS
    from solver.environment import (
        Adaptive, Environment, LocalSession, classical_removal, classical_removal_exact_q,
    )
    from solver.outer import Genome

    parent_affinity = json.loads(os.environ.get('PARENT_AFFINITY', '[0,1,2,3]'))
    worker_cpus = json.loads(os.environ.get('WORKER_CPUS', '[0,1,2,3]'))
    worker_procs = int(os.environ.get('WORKER_PROCS', '4'))
    psutil.Process().cpu_affinity(parent_affinity)

    BUDGET = float(os.environ['CASE_SECONDS'])
    CAP = 7
    SEED = int(os.environ['CASE_SEED'])
    IID = os.environ['CASE_IID']
    active_objectives = tuple(json.loads(os.environ['ACTIVE_OBJECTIVES']))
    methods = json.loads(os.environ['METHODS'])

    cfg = load_config(F / 'evaluation_source/eval_config.json')
    cfg.project_root = str(F / 'physical')
    cfg.cpu_workers = 0
    cfg.step5_reference_penalty = 1.0
    pool = Pool(cfg)

    needs_torch = bool({'ours', 'dr_alns'}.intersection(methods))
    actor = None
    dr_actor = None
    experts = None
    if needs_torch:
        import torch
        from dr_alns import DRALNSController, REPAIR_NAMES
        from expert_features import FrozenExperts
        from network import ObjectiveSetController, policy_input
        from stage2_session import raw_context
        from stage2_structured import route_context
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        assert torch.cuda.is_available(), 'CUDA required for neural methods'
        if 'ours' in methods:
            actor = ObjectiveSetController().cuda()
            ours_path = os.environ.get('OURS_GATE_PATH', os.environ.get('GATE_PATH'))
            actor.load_state_dict(torch.load(ours_path, map_location='cuda', weights_only=True))
            actor.eval()
            experts = FrozenExperts(cfg)
        if 'dr_alns' in methods:
            dr_actor = DRALNSController().cuda()
            dr_path = os.environ.get('DR_GATE_PATH', os.environ.get('GATE_PATH'))
            dr_actor.load_state_dict(torch.load(dr_path, map_location='cuda', weights_only=True))
            dr_actor.eval()

    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    for k in range(worker_procs):
        q.put([worker_cpus[k % len(worker_cpus)]])
    barrier = ctx.Barrier(worker_procs)
    ex = ProcessPoolExecutor(worker_procs, mp_context=ctx, initializer=worker_init, initargs=(q, barrier))
    reports = []
    try:
        fs = [ex.submit(ready, k) for k in range(worker_procs)]
        pids = [f.result(timeout=120) for f in fs]
        assert len(set(pids)) == worker_procs
        inst, row, box, _ = pool.load(IID)
        fs = [ex.submit(warm_worker, IID) for _ in range(worker_procs)]
        assert len(set(f.result(timeout=120) for f in fs)) == worker_procs

        if needs_torch:
            warm_env = Environment(pool, IID, cfg, np.ones(5) / 5)
            warm_session = LocalSession(warm_env, Adaptive(len(warm_env.q_values)), SEED, 30.0, 30.0, 30.0)
            obs = warm_session.prepare()
            phys = obs['x'][1:, [18, 17, 19, 12, 13]].numpy()
            route = route_context(inst, warm_env.routes, phys)
            warm_row = policy_input(
                warm_env, phys, route, [1, 1, 0, 0, 0, 0, 1], warm_env.archive,
                0, 0.0, scalar_only=('ours' not in methods),
            )
            if 'ours' in methods:
                experts.fill([obs], [warm_row], [warm_env.preference], [[0.0, 0.0]])
                with torch.no_grad():
                    actor.parameters_for([warm_row])
            if 'dr_alns' in methods:
                with torch.no_grad():
                    dr_actor.distributions([warm_row])
            torch.cuda.synchronize()

        initial_reference = None
        for method in methods:
            neural = method == 'ours'
            dr = method == 'dr_alns'
            is_nsga2 = method == 'nsga2'
            is_ma = method == 'moead_ma'
            is_alns_t = method == 'alns_t'
            classic = method in ('alns', 'alns_t')
            search_type = NSGA2Search if is_nsga2 else MultiObjectiveSearch

            timer = time.perf_counter()
            deadline = timer + BUDGET
            search = search_type(pool, IID, cfg, SEED, active_objectives, heuristic=classic)
            if is_alns_t:
                search.adaptive = [
                    SelectedAdaptive(search.base.q_values, search.base.instance.n_customers, ALNS_T_PARAMS)
                    for _ in search.ref_dirs
                ]
            alg = search.algorithm
            initial = [dict(routes=copy.deepcopy(p.X[0].routes), objectives=p.F.tolist()) for p in alg.pop]
            for point in initial:
                physical(row, point)
            if initial_reference is None:
                initial_reference = initial
            else:
                assert initial_reference == initial, 'Common initial population differs'

            n_dirs = len(search.ref_dirs)
            archive = search.archive
            initial_archive = copy.deepcopy(archive)
            stall = [0] * n_dirs
            historical = [None] * n_dirs
            last_repair = [0.0] * n_dirs
            rate = OpportunityEMA()
            generation = 0
            stats = [
                dict(calls=0, completed_sessions=0, attempts=0, accepted=0, improvements=0, worse=0, late=0)
                for _ in range(n_dirs)
            ]

            initial_seconds = time.perf_counter() - timer
            point_events = [dict(seconds=initial_seconds, objectives=p['objectives']) for p in archive]
            records = []
            step_totals = [[0, 0] for _ in range(CAP)]
            batch_count = 0
            physical_count = len(initial)

            while time.perf_counter() < deadline:
                batch_start = time.perf_counter()
                source = alg.pop.copy()
                ref = search.base.offset + search.base.scales * np.asarray(search.base.box['reference'])
                ideal, span = dynamic_coordinates([p['objectives'] for p in archive], search.base.scales, ref, active_objectives)

                def vary():
                    children = []
                    if is_nsga2:
                        pairs = iter(search.parent_pairs(source, 16))
                        order = list(range(16))
                    else:
                        order = search.selected()
                    for idx, k in enumerate(order):
                        if time.perf_counter() >= deadline:
                            break
                        parents = (
                            source[np.asarray([next(pairs)])]
                            if is_nsga2
                            else alg.selection.do(
                                alg.problem, source, 1, alg.mating.crossover.n_parents,
                                neighbors=[alg.neighbors[k]],
                            )
                        )
                        off = np.random.choice(alg.mating.do(alg.problem, source, 1, parents=parents, n_max_iterations=1))
                        g = off.X[0]
                        routes = g.routes
                        if not pool.api.feasible(search.base.solution(routes), search.base.instance):
                            routes = g.fallback
                        off.set('X', np.asarray([Genome(copy.deepcopy(routes), copy.deepcopy(routes))], dtype=object))
                        off.set('F', search.base.evaluate(routes))
                        children.append((int(k), off))
                    return order, children

                order, children = search._random_call(vary)
                if not children or time.perf_counter() >= deadline:
                    break

                if is_nsga2:
                    # Standard NSGA-II: evaluate crossover offspring + 1-step classical route mutation on worker pool.
                    mut_tasks = []
                    valid_children = []
                    for idx, (k, off) in enumerate(children):
                        if time.perf_counter() >= deadline:
                            break
                        routes = off.X[0].routes
                        objs = np.asarray(off.F, dtype=float)
                        physical(row, dict(routes=routes, objectives=objs))
                        physical_count += 1
                        admitted = time.perf_counter()
                        if admitted >= deadline:
                            break
                        archive = union(archive, [dict(routes=copy.deepcopy(routes), objectives=objs.tolist())], active_objectives)
                        point_events.append(dict(seconds=admitted - timer, objectives=objs.tolist()))
                        mut_seed = int(SEED + 1009 * (batch_count * 32 + idx) + 17)
                        mut_tasks.append(dict(
                            iid=IID, routes=copy.deepcopy(routes), objectives=objs.tolist(),
                            active=active_objectives, row=row, seed=mut_seed, deadline=deadline,
                        ))
                        valid_children.append((k, off))
                    if not mut_tasks or time.perf_counter() >= deadline:
                        break
                    fs = [ex.submit(nsga2_mutate_job, t) for t in mut_tasks]
                    mut_results = [f.result(timeout=40) for f in fs]
                    offspring = []
                    for (k, off), r in zip(valid_children, mut_results):
                        stats[k % n_dirs]['calls'] += 1
                        stats[k % n_dirs]['attempts'] += r['attempts']
                        if r['mutated'] and r['checked'] < deadline:
                            physical_count += 1
                            stats[k % n_dirs]['accepted'] += 1
                            stats[k % n_dirs]['improvements'] += 1
                            m_routes = r['routes']
                            m_obj = np.asarray(r['objectives'], dtype=float)
                            archive = union(archive, [dict(routes=copy.deepcopy(m_routes), objectives=m_obj.tolist())], active_objectives)
                            point_events.append(dict(seconds=r['checked'] - timer, objectives=m_obj.tolist()))
                            off.set('X', np.asarray([Genome(copy.deepcopy(m_routes), copy.deepcopy(m_routes))], dtype=object))
                            off.set('F', m_obj)
                            records.append(dict(completed_seconds=r['checked'] - timer, candidate_objectives=m_obj.tolist()))
                        offspring.append(off)
                    if offspring and time.perf_counter() < deadline:
                        search._random_call(lambda: search.select_survivors(offspring))
                    generation += 1
                    batch_count += 1
                    continue

                # MOEA/D-DRA family: ours, dr_alns, alns, alns_t, moead_ma
                score = lambda values, weight: dynamic_score(
                    values, weight, ideal, span, ref, search.base.scales, 1.0, 1e-3, active_objectives
                )
                v_rate = 0.0 if dr else rate.value(score)
                local_started = time.perf_counter()
                record_start = len(records)
                lanes = []
                for k, off in children:
                    if time.perf_counter() >= deadline:
                        break
                    env = Environment(pool, IID, cfg, search.ref_dirs[k], routes=off.X[0].routes, active_objectives=active_objectives)
                    env.dynamic_ideal = ideal.copy()
                    env.dynamic_span = span.copy()
                    if time.perf_counter() >= deadline:
                        break
                    physical(row, dict(routes=env.routes, objectives=env.objectives))
                    physical_count += 1
                    admitted = time.perf_counter()
                    if admitted >= deadline:
                        break
                    archive = union(archive, env.archive, active_objectives)
                    point_events.append(dict(seconds=admitted - timer, objectives=env.objectives.tolist()))
                    lane_started = time.perf_counter()
                    remaining = max(0.0, deadline - lane_started)
                    local_budget = max(1e-9, remaining)
                    s = LocalSession(env, search.adaptive[k], int(SEED + 1009 * (batch_count * n_dirs + k)), BUDGET, remaining, local_budget)
                    s.budget = local_budget
                    s.outer_deadline = deadline
                    s.solver_task_deadline = deadline
                    v_deadline = lane_started + remaining
                    s.repair_seconds_since_refresh = 0.0
                    s.last_gnn_refresh_seconds = 0.0
                    s.dirty_since_refresh = False
                    s.adaptive.best = env.score(env.objectives)
                    lanes.append(dict(
                        k=k, s=s, off=off, virtual_deadline=v_deadline, lane_started=lane_started,
                        step=0, bestscore=env.score(env.objectives), best_routes=copy.deepcopy(env.routes),
                        best_obj=env.objectives.copy(),
                        rng=np.random.default_rng(np.random.SeedSequence([SEED, batch_count, k, 719])),
                        transition=Session(
                            env.score(env.objectives), env.score(env.objectives),
                            calibrated_temperature(0.01, 0.5), calibrated_temperature(0.0001, 0.5),
                        ),
                        historical_start=None if historical[k] is None else env.score(historical[k]),
                    ))
                    stats[k]['calls'] += 1
                if not lanes:
                    break

                ma_sessions = []
                if is_ma:
                    ma_sessions = collect_ma(ex, lanes, IID, BUDGET, deadline, timer, row, archive, records, stats)
                    point_events.extend(
                        dict(seconds=x['completed_seconds'], objectives=x['candidate_objectives'])
                        for x in records[record_start:]
                    )
                    physical_count += sum(c['feasible'] + c['late'] for vs in ma_sessions for c in vs['counters'].values())
                else:
                    for j in range(CAP):
                        if time.perf_counter() >= deadline:
                            break
                        active_lanes = []
                        policy_rows = []
                        observations = []
                        preferences = []
                        dynamics = []
                        for v in lanes:
                            s = v['s']
                            env = s.env
                            s.elapsed = max(0.0, s.global_start - (v['virtual_deadline'] - time.perf_counter()))
                            if v['transition'].closed or s.remaining() <= 0:
                                continue
                            observation = s.prepare(include_observation=neural or dr)
                            if neural or dr:
                                physical_features_now = observation['x'][1:, [18, 17, 19, 12, 13]].numpy()
                                route = route_context(env.instance, env.routes, physical_features_now)
                                elapsed = time.perf_counter() - timer
                                state = v['transition'].state(max(0.0, 1.0 - elapsed / BUDGET))
                                policy_rows.append(policy_input(
                                    env, physical_features_now, route, state, archive,
                                    stall[v['k']], last_repair[v['k']], scalar_only=dr,
                                ))
                                if neural:
                                    observation['context'] = torch.from_numpy(raw_context(s))
                                    observations.append(observation)
                                    preferences.append(env.preference)
                                    ids = list(active_objectives)
                                    z = (env.objectives[ids] - ideal[ids]) / span[ids]
                                    dynamics.append([z.mean(), (env.preference[ids] * z).max()])
                                else:
                                    del policy_rows[-1]['physical'], policy_rows[-1]['route']
                            active_lanes.append(v)
                        if not active_lanes:
                            break
                        if neural:
                            next_hidden = experts.fill(observations, policy_rows, preferences, dynamics)
                            actions = actor.sample(
                                policy_rows,
                                [v['s'].cache_rng for v in active_lanes],
                                [v['s'].env.neighbors for v in active_lanes],
                                record=False,
                            )
                        elif dr:
                            actions = dr_actor.sample(
                                policy_rows,
                                [v['s'].cache_rng for v in active_lanes],
                                record=False,
                            )

                        tasks = []
                        used = []
                        for index, v in enumerate(active_lanes):
                            s = v['s']
                            env = s.env
                            k = v['k']
                            if time.perf_counter() >= deadline:
                                s.pending = None
                                continue
                            if neural:
                                action = actions[index]
                                v['cache_hidden'] = next_hidden[index:index + 1].clone()
                                removed = env.deletion(action)
                                from action_rules import select_coupled_repair
                                repair_names = ('greedy', 'noisy_greedy', 'regret2', 'regret3')
                                repair_weights = [
                                    s.adaptive.selector.repair_weights[REPAIRERS.index(name)]
                                    for name in repair_names
                                ]
                                choice = select_coupled_repair(
                                    len(removed), env.instance.n_customers, action['mode'],
                                    j, s.pending[1], repair_weights, s.rng,
                                )
                                s.pending = (s.pending[0], REPAIRERS.index(repair_names[choice]))
                            elif dr:
                                action = actions[index]
                                removed = classical_removal_exact_q(env, action['kind'], action['q'], s.rng)
                                action['removed'] = removed
                                s.pending = (s.pending[0], REPAIRERS.index(REPAIR_NAMES[action['repair']]))
                            else:
                                removed = classical_removal(env, s.pending[0], s.rng)
                                action = dict(q=len(removed), removed=removed)
                            assert len(set(removed)) == len(removed) and 1 <= len(removed) <= env.instance.n_customers
                            v['action'] = action
                            v['before_routes'] = copy.deepcopy(env.routes)
                            v['before_obj'] = env.objectives.copy()
                            v['before_score'] = env.score(env.objectives)
                            v['before_stagnation'] = env.stagnation
                            if time.perf_counter() >= deadline:
                                s.pending = None
                                continue
                            repairer = REPAIRERS[s.pending[1]]
                            tasks.append(dict(
                                iid=IID, k=k, destroy_index=int(s.pending[0]), repair_index=int(s.pending[1]),
                                routes=copy.deepcopy(env.routes), removed=list(removed), repair=repairer,
                                weight=env.preference.copy(), scalar_context=env.scalar_context(),
                                seed=int(s.rng.integers(0, 2**31 - 1)),
                                deadline=min(deadline, time.perf_counter() + cfg.repair_seconds),
                            ))
                            used.append(v)
                        if not tasks:
                            break
                        fs = [ex.submit(repair_job, t) for t in tasks]
                        returned = [f.result(timeout=40) for f in fs]
                        for v, task, res in zip(used, tasks, returned):
                            k = v['k']
                            s = v['s']
                            env = s.env
                            r = res['result']
                            stats[k]['attempts'] += 1
                            v['step'] += 1
                            last_repair[k] = res['finished'] - res['started']
                            old_best = v['bestscore']
                            candidate_score = None
                            delta = None
                            u = None
                            accepted = False
                            improved = False
                            late = bool(r['timeout'] or res['finished'] > deadline)
                            t_checked = None
                            if not late and time.perf_counter() < deadline:
                                fn = env.api.repair
                                env.api.repair = lambda *args, _r=r, **kw: _r
                                try:
                                    out = env.step(
                                        v['action'], task['repair'], task['seed'], deadline,
                                        removal_override=task['removed'] if classic else None,
                                    )
                                finally:
                                    env.api.repair = fn
                                late = bool(out['timeout'])
                                candidate_score = out['candidate_score']
                                if r['feasible'] and not late:
                                    physical(row, dict(routes=r['routes'], objectives=r['objectives']))
                                    physical_count += 1
                                    t_checked = time.perf_counter()
                                    late = t_checked >= deadline
                                if candidate_score is not None and not late:
                                    delta = candidate_score - v['before_score']
                                    u = float(v['rng'].random())
                                decision = v['transition'].transition(
                                    candidate_score, u if u is not None else 0.0,
                                    feasible=bool(r['feasible'] and candidate_score is not None),
                                    on_time=not late,
                                )
                                accepted = decision['accepted']
                                if accepted:
                                    env.routes = copy.deepcopy(r['routes'])
                                    env.objectives = np.asarray(r['objectives'], float)
                                    stats[k]['accepted'] += 1
                                    stats[k]['worse'] += int(delta > 0)
                                else:
                                    env.routes = v['before_routes']
                                    env.objectives = v['before_obj']
                                if accepted and candidate_score < old_best:
                                    improved = True
                                    v['bestscore'] = candidate_score
                                    v['best_routes'] = copy.deepcopy(env.routes)
                                    v['best_obj'] = env.objectives.copy()
                                    stats[k]['improvements'] += 1
                                env.last_accepted = accepted
                                env.last_reward = max(0.0, old_best - v['bestscore'])
                                env.stagnation = 0 if improved else v['before_stagnation'] + 1
                                feedback = dict(
                                    out,
                                    accepted=(bool(accepted and delta < 0) if classic else improved),
                                    reward=env.last_reward,
                                )
                                s.adaptive.update(
                                    *s.pending, feedback,
                                    env.score(env.objectives) if classic else v['bestscore'],
                                )
                                if neural:
                                    s.hidden = v['cache_hidden']
                                s.step_in_session += 1
                                s.repair_seconds_since_refresh += r['seconds']
                                if not late and time.perf_counter() < deadline:
                                    archive = union(archive, env.archive, active_objectives)
                                    if r['feasible']:
                                        point_events.append(dict(seconds=t_checked - timer, objectives=r['objectives']))
                            else:
                                late = True
                            stats[k]['late'] += int(late)
                            s.pending = None
                            if 1 <= v['step'] <= CAP:
                                step_totals[v['step'] - 1][0] += int(v['action']['q'])
                                step_totals[v['step'] - 1][1] += 1
                            records.append(dict(
                                direction=k, late=late,
                                completed_seconds=None if t_checked is None else t_checked - timer,
                                candidate_objectives=r['objectives'] if r['feasible'] and not late else None,
                            ))

                local_seconds = time.perf_counter() - local_started
                completed = []
                for v in lanes:
                    k = v['k']
                    before = np.asarray(v['off'].F, float)
                    after = v['best_obj']
                    gain = max(0.0, float(v['s'].env.score(before) - v['s'].env.score(after)))
                    complete = (
                        (v.get('vnd_complete', False) if is_ma else v['step'] == CAP)
                        and not any(r.get('late') for r in records[record_start:] if r.get('direction') == k)
                    )
                    if complete:
                        completed.append(dict(
                            batch=batch_count, direction=k, steps=v['step'], complete=True,
                            gain=gain, seconds=local_seconds, v_rate=v_rate,
                            net_return=gain - v_rate * local_seconds,
                            before=before.tolist(), after=after.tolist(),
                            weight=search.ref_dirs[k].tolist(),
                        ))
                ids = {(r['batch'], r['direction']) for r in completed}
                if not dr:
                    rate.observe(completed, local_seconds)
                decomp = alg.decomposition
                decomp.dynamic_ideal = ideal
                decomp.dynamic_span = span
                decomp.reference = ref
                decomp.penalty = 1.0
                for v in lanes:
                    if (batch_count, v['k']) in ids:
                        k = v['k']
                        stats[k]['completed_sessions'] += 1
                        if historical[k] is None or v['bestscore'] < v['historical_start']:
                            historical[k] = v['best_obj'].copy()
                            stall[k] = 0
                        else:
                            stall[k] += 1
                for v in lanes:
                    if time.perf_counter() >= deadline:
                        break
                    off = v['off']
                    off.set('X', np.asarray([Genome(copy.deepcopy(v['best_routes']), copy.deepcopy(v['best_routes']))], dtype=object))
                    off.set('F', v['best_obj'])
                    alg.ideal = np.minimum(alg.ideal, off.F)
                    alg._replace(v['k'], off)
                generation += 1
                search.update_utility(generation)
                batch_count += 1

            online_seconds = time.perf_counter() - timer
            if neural:
                assert all(not p.requires_grad and p.grad is None for p in experts.model.parameters())
            for p in archive:
                physical(row, p)
            for p in search.algorithm.pop:
                physical(row, dict(routes=p.X[0].routes, objectives=p.F))
            assert all(
                r['completed_seconds'] is None or r['completed_seconds'] <= BUDGET
                for r in records if r['candidate_objectives'] is not None
            )
            assert all(e['seconds'] <= BUDGET for e in point_events), 'Late archive point event'

            report = dict(
                method=method,
                split=pool.split,
                active_objectives=list(search.active),
                directions=len(search.ref_dirs),
                reference_directions=search.ref_dirs.tolist(),
                scales=search.base.scales.tolist(),
                iid=IID,
                seed=SEED,
                budget_seconds=BUDGET,
                online_seconds=online_seconds,
                initial_seconds=initial_seconds,
                initial_population=initial,
                initial_archive=initial_archive,
                archive=archive,
                batch_count=batch_count,
                attempt_count=len(records),
                step_totals=step_totals,
                per_direction=stats,
                physical_audit_passed=True,
                physical_checks_online=physical_count,
                workers=16,
                worker_procs=worker_procs,
                parent_affinity=parent_affinity,
                worker_cpus=worker_cpus,
                training=False,
            )
            write(f'results/{method}.json', report)
            reports.append(report)
            print(
                method, 'DONE',
                json.dumps(dict(
                    iid=IID, m=len(active_objectives), seed=SEED,
                    online_seconds=round(online_seconds, 2),
                    batches=batch_count, attempts=len(records), archive=len(archive),
                )),
                flush=True,
            )
        tag = '_'.join(methods)
        write(f'status/COMPLETE_{tag}.json', dict(
            passed=True, searches=len(reports), physical_audit=True,
            active_objectives=list(active_objectives), methods=methods,
        ))
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        import traceback
        write(f'status/FAILURE_{os.getpid()}.json', dict(error=traceback.format_exc()))
        raise
