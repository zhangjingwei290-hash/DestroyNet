"""MOEA/D with a full reference population and 16 utility-selected local sessions."""
import copy
import time

import numpy as np
from pymoo.core.problem import Problem
from pymoo.core.termination import NoTermination
from pymoo.operators.mutation.nom import NoMutation
from pymoo.util.ref_dirs import get_reference_directions

from objective_space import dynamic_score, union
from settings import PARTITIONS, WORKERS
from solver.environment import Adaptive, Environment
from solver.outer import FixedTchebycheff, InitialRoutes, RouteExchange, RoutedMOEAD, Search


def reference_directions(active):
    local = get_reference_directions('das-dennis', len(active), n_partitions=PARTITIONS[len(active)])
    embedded = np.zeros((len(local), 5))
    embedded[:, active] = local
    return embedded


class Decomposition(FixedTchebycheff):
    def _do(self, F, weights, **kwargs):
        return dynamic_score(F, weights, self.dynamic_ideal, self.dynamic_span,
                             self.reference, self.scale, self.penalty, 1e-3, self.active)


class Population(RoutedMOEAD):
    def _replace(self, k, off):
        # Reuse the route solver's parent/neighbor replacement contract.
        ids = list(self.decomposition.active)
        neighbors = [int(j) for j in self.neighbors[k]]
        old = {j: self.pop[j].F.copy() for j in neighbors}
        old.setdefault(k, self.pop[k].F.copy())
        candidate = off.F[ids]
        same = {j: np.allclose(candidate, f[ids], atol=1e-7, rtol=0.) for j, f in old.items()}
        old_score = self.decomposition._do(np.asarray(list(old.values())), self.ref_dirs[list(old)])
        new_score = self.decomposition._do(off.F, self.ref_dirs[list(old)])
        gains = dict(zip(old, old_score - new_score))
        dominates = {j: np.all(candidate <= f[ids]) and np.any(candidate < f[ids]) for j, f in old.items()}
        if not same[k] and (dominates[k] or gains[k] > 0):
            self.pop[k] = off
        eligible = []
        for j in neighbors:
            if j == k or same[j] or any(same[t] for t in neighbors if t != j):
                continue
            if dominates[j]:
                self.pop[j] = off
            elif gains[j] > 0:
                eligible.append((gains[j], j))
        for _, j in sorted(eligible, key=lambda item: (-item[0], item[1]))[:2]:
            self.pop[j] = off


class MultiObjectiveSearch(Search):
    def _initialize(self, pool, iid, cfg, seed, active, heuristic):
        self.started = time.perf_counter()
        self.active = active
        self.ref_dirs = reference_directions(active)
        self.base = Environment(pool, iid, cfg, self.ref_dirs[0], active_objectives=active)
        ref = self.base.offset + self.base.scales * np.asarray(self.base.box['reference'])
        decomposition = Decomposition(self.base.offset, self.base.scales, ref)
        decomposition.dynamic_ideal = self.base.offset
        decomposition.dynamic_span = self.base.scales
        decomposition.active = active
        self.problem = Problem(n_var=1, n_obj=5, vtype=object)
        self.algorithm = Population(ref_dirs=self.ref_dirs, n_neighbors=15, prob_neighbor_mating=.9,
                                    decomposition=decomposition, sampling=InitialRoutes(self.base),
                                    crossover=RouteExchange(), mutation=NoMutation())
        self.algorithm.setup(self.problem, termination=NoTermination(), seed=int(seed), verbose=False)
        self.adaptive = [Adaptive(len(self.base.q_values), heuristic=heuristic) for _ in self.ref_dirs]
        self.archive = []
        global_rng = np.random.get_state()
        np.random.seed(seed)
        try:
            infills = self.algorithm.ask()
            for off in infills:
                values = self.base.evaluate(off.X[0].routes)
                off.set('F', values)
                self.archive = union(self.archive, [dict(routes=off.X[0].routes,
                                                         objectives=values.tolist())], active)
            self.algorithm.tell(infills=infills)
            self.numpy_state = np.random.get_state()
        finally:
            np.random.set_state(global_rng)
        self.utility = np.ones(len(self.ref_dirs))
        self.extremes = np.flatnonzero(np.count_nonzero(self.ref_dirs, axis=1) == 1).tolist()
        self.utility_baseline = self.algorithm.pop.get('F').copy()
        self.utility_updates = 0

    def selected(self):
        chosen = self.extremes.copy()
        pool = list(set(range(len(self.ref_dirs))) - set(chosen))
        while len(chosen) < min(WORKERS, len(self.ref_dirs)):
            tournament = np.random.choice(pool, min(10, len(pool)), replace=False)
            winner = int(tournament[np.argmax(self.utility[tournament])])
            chosen.append(winner)
            pool.remove(winner)
        return np.random.permutation(chosen).tolist()

    def update_utility(self, generation):
        if generation % max(5, len(self.ref_dirs) // WORKERS):
            return
        current = self.algorithm.pop.get('F')
        score = self.algorithm.decomposition._do
        previous_score = score(self.utility_baseline, self.ref_dirs)
        improvement = (previous_score - score(current, self.ref_dirs)) / np.maximum(abs(previous_score), 1e-12)
        self.utility = np.where(improvement > .001, 1.,
                                self.utility * np.clip(.95 + .05 * improvement / .001, 0., 1.))
        self.utility_baseline = current.copy()
        self.utility_updates += 1
