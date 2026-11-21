"""Joint macro and micro PPO with balanced replay and an independent critic."""
from collections import defaultdict
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from network import ObjectiveSetEncoder, group_indices
from dr_alns import scalar_state


class Critic(nn.Module):
    def __init__(self, expert_priors=True):
        super().__init__()
        self.expert_priors = expert_priors
        if expert_priors:
            self.objectives = ObjectiveSetEncoder()
        self.value = nn.Sequential(nn.Linear(67 if expert_priors else 32, 96), nn.SiLU(), nn.Linear(96, 64),
                                   nn.SiLU(), nn.Linear(64, 1))

    def forward(self, rows):
        device = next(self.parameters()).device
        search = torch.as_tensor(np.stack([r['search'] for r in rows]), device=device)
        if not self.expert_priors:
            features = search.new_zeros((len(rows), 32))
            for indices in group_indices(rows):
                tokens = torch.as_tensor(np.stack([rows[i]['tokens'] for i in indices]), device=device)
                ids = torch.as_tensor(np.stack([rows[i]['objective_ids'] for i in indices]), device=device)
                features[indices] = scalar_state(tokens, ids, search[indices])
            return self.value(features).squeeze(-1)
        tokens = [torch.as_tensor(r['tokens'], device=device) for r in rows]
        padded = pad_sequence(tokens, batch_first=True)
        lengths = torch.as_tensor([len(t) for t in tokens], device=device)
        padding = torch.arange(padded.shape[1], device=device)[None] >= lengths[:, None]
        objective_ids = pad_sequence([torch.as_tensor(r['objective_ids'], device=device) for r in rows],
                                     batch_first=True)
        modes = torch.as_tensor(np.stack([r['base_mode'] for r in rows]), device=device).softmax(-1)
        beta = torch.as_tensor(np.stack([r['base_ab'] for r in rows]), device=device)
        concentration = beta.sum(-1)
        priors = torch.cat((modes, beta[..., 0]/concentration, concentration/6.), dim=-1)
        expert_summary = torch.cat((priors.mean(1), priors.std(1, unbiased=False)), dim=-1)
        features = torch.cat((self.objectives(padded, objective_ids, padding), search, expert_summary), -1)
        return self.value(features).squeeze(-1)


def return_stratum(row):
    return row['n'], row['m'], row['stage']


def return_moments(replay):
    grouped = defaultdict(list)
    for cycle in replay.cycles:
        for group in cycle.values():
            grouped[return_stratum(group[0])].extend(r['session_return'] for r in group)
    return {key: (float(np.mean(values)), max(float(np.std(values)), 1e-8))
            for key, values in grouped.items()}


def targets(rows, moments, device):
    standardized = []
    for row in rows:
        mean, scale = moments[return_stratum(row)]
        standardized.append((row['session_return']-mean)/scale)
    return torch.tensor(standardized, device=device, dtype=torch.float32)


def balanced_advantages(rows, residual):
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row['n'], row['stage']].append(i)
    advantage = torch.empty_like(residual)
    for indices in strata.values():
        values = residual[indices]
        advantage[indices] = (values-values.mean())/(values.std(unbiased=False)+1e-8)
    return advantage


def explained_variance(target, prediction):
    variance = target.var(unbiased=False)
    return float(1 - (target - prediction).var(unbiased=False)/variance) if variance > 1e-12 else 0.


def actor_step(actor, optimizer, rows, advantages, behavior_cycle=None):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for indices in group_indices(rows):
        group = [rows[i] for i in indices]
        macro, micro, entropy = actor.evaluate_actions(group)
        old = macro.new_tensor([r['old_macro']+r['old_micro'] for r in group])
        log_ratio = macro + micro - old
        if behavior_cycle is not None:
            historical = torch.tensor([r['behavior_cycle'] < behavior_cycle for r in group],
                                      device=macro.device)
            log_ratio = torch.where(historical, log_ratio.clamp(-math.log(4.), math.log(4.)), log_ratio)
        ratio = log_ratio.exp()
        adv = advantages[indices]
        clipped = torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv)
        loss = -(clipped + .002*entropy).sum()/len(rows)
        loss.backward()
        losses.append(float(loss.detach()))
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=sum(losses), grad_norm=float(norm))


@torch.no_grad()
def logprobs(actor, rows):
    result = np.empty(len(rows))
    for indices in group_indices(rows):
        for start in range(0,len(indices),16):
            ids = indices[start:start+16]
            macro,micro,_ = actor.evaluate_actions([rows[i] for i in ids])
            result[ids] = (macro+micro).cpu().numpy()
    return result


def update(actor, critic, actor_opt, critic_opt, replay, rng):
    device = actor.device
    steps = 20
    moments = return_moments(replay)
    kl_rows = replay.balanced(rng, 576)
    kl_targets = targets(kl_rows,moments,device)
    critic_history = []
    for _ in range(20):
        for _ in range(steps):
            rows = replay.balanced(rng)
            loss = (critic(rows)-targets(rows,moments,device)).square().mean()
            critic_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1., error_if_nonfinite=True)
            critic_opt.step()
        with torch.no_grad():
            ev = explained_variance(kl_targets, critic(kl_rows))
        critic_history.append(ev)
        if ev >= .50:
            break
    start_ll = logprobs(actor, kl_rows)
    old_ll = np.asarray([r['old_macro']+r['old_micro'] for r in kl_rows])
    history = []
    for epoch in range(3):
        weights = copy.deepcopy(actor.state_dict())
        opt_state = copy.deepcopy(actor_opt.state_dict())
        for _ in range(steps):
            rows = replay.balanced(rng)
            with torch.no_grad():
                advantage = balanced_advantages(rows, targets(rows,moments,device)-critic(rows))
            receipt = actor_step(actor, actor_opt, rows, advantage, replay.cycle)
        end_ll = logprobs(actor,kl_rows)
        kl = float(.5*np.mean((end_ll-start_ll)**2))
        accepted = np.isfinite(kl) and kl <= .015
        history.append(dict(**receipt,epoch=epoch+1,approx_kl=kl,
                            behavior_kl=float(.5*np.mean((end_ll-old_ll)**2)),accepted=bool(accepted)))
        if not accepted:
            actor.load_state_dict(weights)
            actor_opt.load_state_dict(opt_state)
            break
    return dict(critic_ev=ev, critic_history=critic_history, actor_epochs=history,
                return_strata=len(moments), historical_ratio_bounds=[.25, 4.],
                microbatches_per_epoch=steps)
