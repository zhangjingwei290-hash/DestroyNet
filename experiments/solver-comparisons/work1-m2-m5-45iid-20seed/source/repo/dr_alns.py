"""Discrete DR-ALNS policy and the uniform frozen-expert baseline."""
import numpy as np
import torch
from torch import nn

from network import ObjectiveSetController
from solver.config import q_values

REPAIR_NAMES = ('greedy', 'noisy_greedy', 'regret2', 'regret3')


def scalar_state(tokens, objective_ids, search):
    fixed = tokens.new_zeros((len(tokens), 5, 3))
    fixed.scatter_(1, objective_ids[..., None].expand(-1, -1, 3), tokens[..., :3])
    return torch.cat((fixed.flatten(1), search), dim=-1)


class DRALNSController(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64),
                                  nn.Tanh(), nn.Linear(64, 18))

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, tokens, objective_ids, search):
        return self.body(scalar_state(tokens, objective_ids, search))

    def distributions(self, rows):
        def stack(name):
            return torch.as_tensor(np.stack([row[name] for row in rows]), device=self.device)
        output = self(stack('tokens'), stack('objective_ids'), stack('search')).double()
        return tuple(torch.distributions.Categorical(logits=head)
                     for head in output.split((4, 10, 4), dim=-1))

    def action_terms(self, actions, distributions):
        destroy, severity, repair = distributions
        kind, qi, repair_id = (torch.tensor([action[key] for action in actions], device=self.device)
                               for key in ('kind', 'qi', 'repair'))
        macro = destroy.log_prob(kind) + severity.log_prob(qi)
        micro = repair.log_prob(repair_id)
        entropy = destroy.entropy() + severity.entropy() + repair.entropy()
        return macro, micro, entropy

    def evaluate_actions(self, rows):
        return self.action_terms([row['action'] for row in rows], self.distributions(rows))

    @torch.no_grad()
    def sample(self, rows, rngs, record=False):
        distributions = self.distributions(rows)
        destroy, severity, repair = [d.probs.cpu().numpy() for d in distributions]
        actions = []
        for row, rng, pd, pq, pr in zip(rows, rngs, destroy, severity, repair):
            kind = int(rng.choice(4, p=pd))
            qi = int(rng.choice(10, p=pq))
            repair_id = int(rng.choice(4, p=pr))
            actions.append(dict(kind=kind, qi=qi, q=int(q_values(row['n'])[qi]), repair=repair_id))
        if record:
            macro, micro, _ = self.action_terms(actions, distributions)
            for row, action, lp_macro, lp_micro in zip(rows, actions, macro.tolist(), micro.tolist()):
                row.update(action=action, old_macro=lp_macro, old_micro=lp_micro)
        return actions


class UniformExpertController(ObjectiveSetController):
    def __init__(self):
        nn.Module.__init__(self)
        self.register_buffer('anchor', torch.empty(0))

    @property
    def device(self):
        return self.anchor.device

    def forward(self, tokens, objective_ids, search, padding=None):
        return search.new_full((len(search),16), 1./16), search.new_zeros((len(search),6))
