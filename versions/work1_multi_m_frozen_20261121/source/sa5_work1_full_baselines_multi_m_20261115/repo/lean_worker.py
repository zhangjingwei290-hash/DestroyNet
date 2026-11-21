import copy
import numpy as np
from objective_space import ProjectedScore

class PhysicalEnvironment(ProjectedScore):
    def __init__(self,pool,iid,cfg,preference):
        inst,row,box,_=pool.load(iid)
        self.api=pool.api;self.instance=inst;self.cfg=cfg;self.preference=np.asarray(preference,dtype=float)
        self.box=copy.deepcopy(box);self.scales=np.asarray(box['scale'],dtype=float);self.offset=np.asarray(box['offset'],dtype=float)
        self.dynamic_ideal, self.dynamic_span = self.offset, self.scales
        self.routes=copy.deepcopy(row['source_solution']);self.objectives=self.evaluate(self.routes)
        self.archive=[dict(routes=copy.deepcopy(self.routes),objectives=self.objectives.tolist())]

    def solution(self, routes):
        return self.api.Solution([self.api.Route(list(r)) for r in routes])

    def evaluate(self, routes):
        sol = self.solution(routes)
        if not self.api.feasible(sol, self.instance):
            raise ValueError("Complete solution failed coverage/capacity/max-delay/depot-return checks")
        values = self.api.evaluate(sol, self.instance).to_array()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite objectives")
        return values

