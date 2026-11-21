"""NSGA-III selection over the active routing objectives."""
import numpy as np
from pymoo.core.population import Population
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from dra import MultiObjectiveSearch


class NSGA3Search(MultiObjectiveSearch):
    def _initialize(self, *args, **kwargs):
        # Initialize through the same sampler and seed as the other methods.
        super()._initialize(*args, **kwargs)
        self.unit_directions = self.ref_dirs[:, self.active]
        self.unit_directions = self.unit_directions / np.linalg.norm(
            self.unit_directions, axis=1, keepdims=True)

    def associate(self, values, ideal, span):
        normalized = (values[:, self.active] - ideal[list(self.active)]) / span[list(self.active)]
        projection = normalized @ self.unit_directions.T
        perpendicular = np.maximum(0., np.sum(normalized**2, axis=1)[:, None] - projection**2)
        niches = perpendicular.argmin(axis=1)
        return niches, perpendicular

    def parent_pairs(self, population, ideal, span, count):
        values = population.get('F')
        _, ranks = NonDominatedSorting().do(values[:, self.active], return_rank=True)
        niches, _ = self.associate(values, ideal, span)
        density = np.bincount(niches, minlength=len(self.ref_dirs))
        crowding = density[niches]
        pairs = []
        for _ in range(count):
            a = self.tournament(ranks, crowding)
            b = self.tournament(ranks, crowding, exclude=a)
            pairs.append([a, b])
        return pairs

    @staticmethod
    def tournament(rank, density, exclude=None):
        eligible = np.arange(len(rank))
        if exclude is not None:
            eligible = eligible[eligible != exclude]
        a, b = np.random.choice(eligible, 2, replace=False)
        return a if (rank[a], density[a]) <= (rank[b], density[b]) else b

    def select_survivors(self, children, ideal, span):
        population = self.algorithm.pop
        size = len(self.ref_dirs)
        merged = Population.merge(population, Population.create(*children))
        values = merged.get('F')
        _, unique = np.unique(values[:, self.active], axis=0, return_index=True)
        unique = np.sort(unique)
        niches, distances = self.associate(values, ideal, span)
        fronts = NonDominatedSorting().do(values[unique][:, self.active])
        survivors = []
        for front in fronts:
            candidates = unique[front]
            if len(survivors) + len(candidates) <= size:
                survivors.extend(candidates.tolist())
                if len(survivors) == size:
                    break
                continue
            density = np.bincount(niches[survivors], minlength=size)
            remaining = candidates.tolist()
            while len(survivors) < size:
                available = np.unique(niches[remaining])
                weakest = available[density[available] == density[available].min()]
                niche = int(np.random.choice(weakest))
                associated = [i for i in remaining if niches[i] == niche]
                picked = (min(associated, key=lambda i: distances[i,niche]) if density[niche] == 0
                          else int(np.random.choice(associated)))
                survivors.append(picked)
                remaining.remove(picked)
                density[niche] += 1
            break
        if len(survivors) < size:
            # Preserve population size when fewer than P objective vectors exist.
            duplicates = np.setdiff1d(np.arange(len(merged)), unique)
            survivors.extend(duplicates[:size-len(survivors)].tolist())
        self.algorithm.pop = merged[survivors]
