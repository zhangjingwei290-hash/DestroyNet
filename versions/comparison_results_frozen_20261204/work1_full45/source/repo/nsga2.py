"""Standard NSGA-II over active routing objectives with classical route mutation."""
import copy
import os
import time
import numpy as np
from pymoo.core.population import Population
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from dra import MultiObjectiveSearch
from vnd_moves import moves

MUTATION_OPS = ('relocate', 'swap', '2opt', '2opt_star')


def crowding_distance(F):
    """Standard Deb et al. (2002) crowding distance for one Pareto front."""
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    cd = np.zeros(n, dtype=float)
    for j in range(m):
        order = np.argsort(F[:, j], kind='mergesort')
        cd[order[0]] = np.inf
        cd[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span <= 1e-12:
            continue
        cd[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return cd


class NSGA2Search(MultiObjectiveSearch):
    """NSGA-II sharing the exact same InitialRoutes population and RouteExchange crossover."""

    def _ranks_and_crowding(self, values):
        active_F = values[:, self.active]
        fronts = NonDominatedSorting().do(active_F)
        ranks = np.empty(len(values), dtype=int)
        cd = np.zeros(len(values), dtype=float)
        for r, front in enumerate(fronts):
            ranks[front] = r
            cd[front] = crowding_distance(active_F[front])
        return fronts, ranks, cd

    def parent_pairs(self, population, count):
        values = population.get('F')
        _, ranks, cd = self._ranks_and_crowding(values)
        pairs = []
        for _ in range(count):
            a = self.tournament(ranks, cd)
            b = self.tournament(ranks, cd, exclude=a)
            pairs.append([a, b])
        return pairs

    @staticmethod
    def tournament(ranks, cd, exclude=None):
        eligible = np.arange(len(ranks))
        if exclude is not None:
            eligible = eligible[eligible != exclude]
        a, b = np.random.choice(eligible, 2, replace=False)
        if ranks[a] != ranks[b]:
            return int(a if ranks[a] < ranks[b] else b)
        if cd[a] != cd[b]:
            return int(a if cd[a] > cd[b] else b)
        return int(a)

    def select_survivors(self, children):
        population = self.algorithm.pop
        size = len(self.ref_dirs)
        merged = Population.merge(population, Population.create(*children))
        values = merged.get('F')
        _, unique = np.unique(values[:, self.active], axis=0, return_index=True)
        unique = np.sort(unique)
        active_F = values[unique][:, self.active]
        fronts = NonDominatedSorting().do(active_F)
        survivors = []
        for front in fronts:
            candidates = unique[front]
            if len(survivors) + len(candidates) <= size:
                survivors.extend(candidates.tolist())
                if len(survivors) == size:
                    break
                continue
            cd = crowding_distance(active_F[front])
            need = size - len(survivors)
            # Break ties randomly to avoid index bias
            noise = np.random.random(len(cd)) * 1e-12
            order = np.argsort(-(cd + noise))[:need]
            survivors.extend(candidates[order].tolist())
            break
        if len(survivors) < size:
            duplicates = np.setdiff1d(np.arange(len(merged)), unique)
            survivors.extend(duplicates[:size - len(survivors)].tolist())
        self.algorithm.pop = merged[survivors]


def nsga2_mutate_job(t):
    """Apply 1-step classical VRPTW route mutation (first feasible move in random neighborhood)."""
    from vnd_runtime import warm, ENVS
    from evaluate_case import physical
    warm(t['iid'])
    env = ENVS[t['iid']]
    env.routes = copy.deepcopy(t['routes'])
    env.objectives = np.asarray(t['objectives'], dtype=float)
    env.active_objectives = t['active']
    rng = np.random.default_rng(t['seed'])
    deadline = t['deadline']
    started = time.perf_counter()
    op = MUTATION_OPS[int(rng.integers(0, len(MUTATION_OPS)))]
    attempts = 0
    max_attempts = 64
    mutated = False
    best_routes = env.routes
    best_obj = env.objectives.copy()
    checked = started
    for trial, q in moves(env.routes, op, rng):
        if time.perf_counter() >= deadline or attempts >= max_attempts:
            break
        attempts += 1
        if not env.api.feasible(env.solution(trial), env.instance):
            continue
        candidate = env.evaluate(trial)
        physical(t['row'], dict(routes=trial, objectives=candidate))
        checked = time.perf_counter()
        if checked >= deadline:
            break
        best_routes = trial
        best_obj = candidate
        mutated = True
        break
    return dict(
        routes=best_routes,
        objectives=best_obj.tolist(),
        op=op,
        attempts=attempts,
        mutated=mutated,
        checked=checked,
        started=started,
        finished=time.perf_counter(),
        pid=os.getpid(),
    )
