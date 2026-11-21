"""Convergence measurements on fixed, physically collected FIT observations."""
import numpy as np
from scipy.special import betainc
import torch

from action_rules import q_bounds
from network import group_indices
from solver.config import q_values


def expected_q(probabilities, a, b, n):
    total = 0.
    for mode, p in enumerate(probabilities):
        lo,hi = q_bounds(mode,n,min(round(.6*n),150))
        if lo == hi:
            total += p*lo
        else:
            threshold = np.log((np.arange(lo,hi)+.5)/lo)/np.log(hi/lo)
            total += p*(lo+(1-betainc(a[mode],b[mode],threshold)).sum())
    return total


@torch.no_grad()
def panel_outputs(actor, rows, dr=False):
    u = np.empty(len(rows))
    q = np.empty(len(rows))
    mode = np.empty((len(rows),4 if dr else 3))
    for indices in group_indices(rows):
        for start in range(0,len(indices),32):
            ids = indices[start:start+32]
            group = [rows[i] for i in ids]
            n = group[0]['n']
            if dr:
                destroy, severity, _ = actor.distributions(group)
                mode[ids] = destroy.probs.cpu().numpy()
                positions = torch.linspace(0., 1., 10, device=actor.device)
                u[ids] = (severity.probs * positions).sum(-1).cpu().numpy()
                q[ids] = severity.probs.cpu().numpy() @ np.asarray(q_values(n), dtype=float)
            else:
                _, logits, a, b = actor.parameters_for(group)
                prob = logits.softmax(-1)
                u[ids] = (prob*a/(a+b)).sum(-1).cpu().numpy()
                mode[ids] = prob.cpu().numpy()
                q[ids] = [expected_q(p,x,y,n) for p,x,y in zip(mode[ids],a.cpu().numpy(),b.cpu().numpy())]
    return dict(u=u,q=q,mode=mode)


def assess(cycle, rows, pred, previous, ev, history):
    from settings import MIN_CYCLES
    delta_u = delta_mode = None
    if previous is not None:
        delta_u = float(abs(pred['u']-previous['u']).mean())
        delta_mode = float(abs(pred['mode']-previous['mode']).mean())
    passed = delta_u is not None and delta_u < .006 and delta_mode < .006
    return dict(cycle=cycle,panel_states=len(rows),delta_u=delta_u,delta_mode=delta_mode,
                critic_ev=ev,drift_pass=passed,
                stability_threshold_met=bool(cycle>=MIN_CYCLES and ev>=.50 and passed
                                              and history and history[-1]['drift_pass']))
