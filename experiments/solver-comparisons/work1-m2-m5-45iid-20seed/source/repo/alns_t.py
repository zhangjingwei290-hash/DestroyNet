"""Tuned ALNS adaptive selector (MOEAD_ALNS_T: medium decay=0.8, max_ratio=0.6)."""
import numpy as np
from alns.select import RouletteWheel
from solver.environment import Adaptive


class SelectedAdaptive(Adaptive):
    """Map an explicitly restricted set of q slots onto unchanged removal code."""
    def __init__(self, q_values, n, parameters):
        super().__init__(len(q_values), heuristic=True)
        self.q_values = q_values
        self.parameters = parameters
        self.allowed = [
            i for i, q in enumerate(q_values)
            if q <= int(np.ceil(n * parameters.get('max_ratio', 1.0)))
        ]
        if not self.allowed:
            self.allowed = [0]
        self.full_to_dense = {
            kind * len(q_values) + qi: kind * len(self.allowed) + j
            for kind in range(4)
            for j, qi in enumerate(self.allowed)
        }
        self.selector = RouletteWheel(
            [5.0, 3.0, 0.0, 0.0],
            parameters['decay'],
            4 * len(self.allowed),
            4,
        )

    def choose(self, rng):
        d, r = (int(x) for x in self.selector(rng, None, None))
        kind, j = divmod(d, len(self.allowed))
        return kind * self.nq + self.allowed[j], r

    def update(self, d, r, result, final_score):
        mapped = self.full_to_dense[d]
        super().update(mapped, r, result, final_score)
