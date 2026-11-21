"""Orthogonal FIT selection and balance over four cycles of complete sessions."""
from collections import defaultdict, deque

import numpy as np

from settings import F, GOALS, SCALES, read


def schedule(cycle):
    block, row = divmod(cycle - 1, 5)
    for i, n in enumerate(SCALES):
        d = (block + i) % 3
        tw = (row + d*2) % 5
        yield f'v5p_train_{n}_d{d}_tw{tw}_{(cycle-1+i)%4}', (n, d, tw)


def validation_panel():
    ids = set(read(F/'data/FIT_MANIFEST.json')['excluded_validation_ids'])
    panel = [f'v5p_validation_{n}_d{d}_tw{(i+d)%5}_0'
             for i,n in enumerate(SCALES) for d in range(3)]
    assert len(panel) == 9 and set(panel) <= ids
    return panel


class ReplayPool:
    def __init__(self):
        self.cycles = deque(maxlen=4)
        self.panel = {}
        self.seen = set()
        self.cycle = 0

    def add(self, cases, rng):
        self.cycle += 1
        strata = {}
        for iid, cell, rows in cases:
            self.seen.add(iid)
            grouped = defaultdict(list)
            for row in rows:
                grouped[row['m'],row['stage']].append(row)
            assert set(grouped) == {(m,stage) for m in GOALS for stage in range(3)}
            for (m,stage), group in grouped.items():
                # Keep an unbiased bounded sample in memory per stratum.
                ids = rng.choice(len(group),min(len(group),256),replace=False)
                strata[cell,m,stage] = [dict(group[i], behavior_cycle=self.cycle) for i in ids]
                key = cell[0],m,stage
                if key not in self.panel:
                    panel_ids = rng.choice(len(group),min(len(group),8),replace=False)
                    self.panel[key] = [group[i] for i in panel_ids]
        self.cycles.append(strata)

    def reference_rows(self):
        assert set(self.panel) == {(n,m,s) for n in SCALES for m in GOALS for s in range(3)}
        return [row for key in sorted(self.panel) for row in self.panel[key]]

    def balanced(self, rng, size=144):
        strata = [group for cycle in self.cycles for group in cycle.values()]
        quota, rem = divmod(size,len(strata))
        order = rng.permutation(len(strata))
        batch = []
        for i,index in enumerate(order):
            group = strata[index]
            batch.extend(group[j] for j in rng.integers(len(group),size=quota+(i<rem)))
        rng.shuffle(batch)
        return batch
