"""Worker-only physical evaluation without graph tensors or neural imports."""
import copy
import numpy as np

def union(archive, points):
    result = list(archive)
    for p in points:
        v = np.asarray(p["objectives"])
        if not any(np.all(np.asarray(other["objectives"]) <= v) for other in result):
            result = [other for other in result if not np.all(v <= np.asarray(other["objectives"]))]
            result.append(copy.deepcopy(p))
    return result

class PhysicalEnvironment:
    def __init__(self,pool,iid,cfg,preference):
        inst,row,box,_=pool.load(iid)
        self.api=pool.api;self.instance=inst;self.cfg=cfg;self.preference=np.asarray(preference,dtype=float)
        self.box=copy.deepcopy(box);self.scales=np.asarray(box['scale'],dtype=float);self.offset=np.asarray(box['offset'],dtype=float)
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

    def scalar_context(self):
        return dict(mins=np.asarray(getattr(self,'dynamic_ideal',self.offset),dtype=np.float64),
            ranges=np.asarray(getattr(self,'dynamic_span',self.scales),dtype=np.float64),
            physical_reference=self.offset+self.scales*np.asarray(self.box['reference']),
            physical_scales=self.scales.copy(),penalty=1.0,tie_eps=1e-3)

    def score(self, values):
        from stage1_mechanisms import dynamic_score
        c=self.scalar_context()
        return float(dynamic_score(values,self.preference,c['mins'],c['ranges'],c['physical_reference'],c['physical_scales'],c['penalty'],c['tie_eps']))
