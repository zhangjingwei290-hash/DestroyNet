"""Keep the original VND; random-q ablation overrides only conditional q selection."""
import copy
import numpy as np
from baseline_search import BenchmarkSearch as OriginalSearch,SelectedAdaptive
class UniformQAdaptive(SelectedAdaptive):
 def __init__(self,q,n,parameters,seed,direction):
  super().__init__(q,n,parameters,state_rule=False)
  self.q_rng=np.random.default_rng(np.random.SeedSequence([seed,direction,20261102]))
  self.executed_slot_counts=np.zeros(len(self.allowed),dtype=np.int64);self.prepared_draws=0;self.executed=0;self.pending_choice=None
 def choose(self,rng):
  original,r=super().choose(rng);kind=original//self.nq
  slot=int(self.q_rng.integers(len(self.allowed)));d=kind*self.nq+self.allowed[slot]
  self.pending_choice=(d,r,slot,kind);self.prepared_draws+=1
  return d,r
 def update(self,d,r,result,final_score):
  assert self.pending_choice is not None and self.pending_choice[:2]==(d,r)
  _,_,slot,kind=self.pending_choice;self.pending_choice=None
  before_d=self.selector.destroy_weights.copy();before_r=self.selector.repair_weights.copy()
  super().update(d,r,result,final_score)
  self.executed_slot_counts[slot]+=1;self.executed+=1
  result.update(random_q_slot=slot,random_q_nominal_ratio=[.01,.02,.05,.1,.2,.3,.4,.6][slot],random_q_destroy_kind=kind,
   random_q_selection='uniform_original8slots_independent_q_rng',destroy_dense_index=self.full_to_dense[d],
   destroy_weight_before=float(before_d[self.full_to_dense[d]]),destroy_weight_after=float(self.selector.destroy_weights[self.full_to_dense[d]]),
   repair_weight_before=float(before_r[r]),repair_weight_after=float(self.selector.repair_weights[r]))
class Search(OriginalSearch):
 def __init__(self,*args,method,parameters=None,**kwargs):
  super().__init__(*args,method=method,parameters=parameters,**kwargs)
  if method=='alns_random_q':
   self.adaptive=[UniformQAdaptive(self.base.q_values,self.base.instance.n_customers,self.parameters,int(self.seed),k) for k in range(16)]
 def report(self):
  result=super().report()
  if self.method=='alns_random_q':
   result['q_ablation']=dict(support='original ALNS-T slots incl aliases',ratios=[.01,.02,.05,.1,.2,.3,.4,.6],probabilities=[.125]*8,decay=.8,
    selector_update='unchanged SelectedAdaptive.update on actual executed joint32 destroy slot and repair',type_marginal='sum of original joint32 destroy weights per type',
    q_rng='independent per direction SeedSequence([search_seed,direction,20261102])',
    directions=[dict(direction=k,prepared=a.prepared_draws,executed=a.executed,slot_counts=a.executed_slot_counts.tolist(),destroy_weights=a.selector.destroy_weights.tolist(),repair_weights=a.selector.repair_weights.tolist()) for k,a in enumerate(self.adaptive)])
  return result
