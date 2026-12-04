import numpy as np

def q_bounds(mode,n,cap):
    if mode not in (0,1,2) or n<1 or cap<1:raise ValueError('Invalid mode/N/cap')
    lo=max(2 if mode==0 else 1,round(.01*n));hi=min(n,int(cap),max(10,round(.60*n)))
    return min(lo,hi),hi

def q_for_mode(u,mode,n,cap):
    lo,hi=q_bounds(mode,n,cap)
    return int(np.rint(lo*((hi/lo)**float(np.clip(u,0.,1.)))))

def select_route_prefix(routes,ordering,node_logits,target,cap):
    selected=[];removed=[];first_oversize=False;limit=min(int(target),int(cap))
    for rid in ordering:
        route=list(routes[int(rid)]);selected.append(int(rid))
        if len(selected)==1:first_oversize=len(route)>cap
        need=limit-len(removed)
        if len(route)<=need:removed.extend(route)
        else:
            order=np.argsort(-np.asarray(node_logits)[np.asarray(route,dtype=int)-1],kind='mergesort')
            removed.extend(int(route[idx]) for idx in order[:need]);break
        if len(removed)>=limit:break
    assert removed and len(removed)==len(set(removed))
    return selected,removed,first_oversize

def coupled_repair_probabilities(q,n,weights):
    w=np.asarray(weights,dtype=np.float64).copy()
    w=np.maximum(w,1e-3)
    multipliers=([3.5,0.,1.,0.] if n>=150 and q/n>=.18 else [2.5,0.,1.2,.3]) if q/n>=.15 or q>=25 else [.6,0.,1.8,2.2]
    w*=multipliers
    return w/w.sum()

def select_coupled_repair(q,n,mode,step,pending_repair_idx,adaptive_repair_weights,rng):
    return int(rng.choice(4,p=coupled_repair_probabilities(q,n,adaptive_repair_weights)))
