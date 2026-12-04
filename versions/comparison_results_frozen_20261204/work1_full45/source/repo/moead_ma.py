"""Bounded classical memetic local search for MOEA/D-MA (4 VRPTW neighborhoods)."""
import time
import numpy as np
from vnd_runtime import vnd_job


def collect_ma(ex, lanes, iid, budget, deadline, timer, row, archive, records, stats):
    """Run bounded 4-neighborhood classical VND (relocate/swap/2opt/2opt_star) per offspring."""
    from objective_space import union
    start = time.perf_counter()
    # Cap per-wave local search so MOEA/D-MA completes rich evolutionary generations on short budgets.
    local_cap = min(3.0, budget / 24.0)
    local_deadline = min(deadline, start + min(local_cap, max(0.0, deadline - start)))
    tasks = [
        dict(
            iid=iid,
            weight=v['s'].env.preference.tolist(),
            active=v['s'].env.active_objectives,
            routes=v['s'].env.routes,
            objectives=v['s'].env.objectives.tolist(),
            ideal=v['s'].env.dynamic_ideal.tolist(),
            span=v['s'].env.dynamic_span.tolist(),
            row=row,
            seed=int(v['s'].rng.integers(0, 2**31 - 1)),
            deadline=local_deadline,
        )
        for v in lanes
    ]
    fs = [ex.submit(vnd_job, t) for t in tasks]
    results = [f.result(timeout=40) for f in fs]
    receipts = []
    for v, r in zip(lanes, results):
        k = v['k']
        v['vnd_complete'] = r['local_optimum']
        v['step'] = sum(c['calls'] for c in r['counters'].values())
        v['best_routes'] = r['routes']
        v['best_obj'] = np.asarray(r['objectives'])
        v['bestscore'] = v['s'].env.score(v['best_obj'])
        for e in r['events']:
            assert e['perf'] <= local_deadline and e['perf'] <= deadline
            archive[:] = union(archive, [e['point']], v['s'].env.active_objectives)
        stats[k]['attempts'] += sum(c['attempts'] for c in r['counters'].values())
        stats[k]['accepted'] += sum(c['accepted'] for c in r['counters'].values())
        stats[k]['improvements'] = stats[k]['accepted']
        for x in r['records']:
            records.append(dict(
                direction=k, step=v['step'], q=x['q'], repair='ma_' + x['op'],
                accepted=x['accepted'], improved_best=x['accepted'], worse_accepted=False,
                late=False, completed_seconds=x['checked'] - timer,
                candidate_objectives=x['candidate_objectives'],
                before_score=x['before_score'], candidate_score=x['candidate_score'],
                temperature=None,
            ))
        receipts.append(dict(
            direction=k, steps=v['step'],
            counters=r['counters'], k=r['k'],
            stop_reason=r['stop_reason'], local_optimum=r['local_optimum'],
            deadline_seconds=local_deadline - timer,
        ))
    return receipts
