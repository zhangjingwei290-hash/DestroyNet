"""Objective-set controller with differentiable soft fusion of frozen experts."""
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from solver.model import Policy, prefix_terms_torch
from stage2_structured import top_prefix, MODE_NAMES
from action_rules import q_for_mode, select_route_prefix

MAX_CONC = 6.


class ObjectiveSetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(6, 64), nn.ELU())
        self.objective_identity = nn.Embedding(6, 64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(64)
        self.seed = nn.Parameter(torch.randn(1, 1, 64)*.1)
        self.pma = nn.MultiheadAttention(64, 4, batch_first=True)
        self.project = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ELU())

    def forward(self, tokens, objective_ids, padding=None):
        h = self.embed(tokens) + self.objective_identity(objective_ids)
        attended = self.attention(h, h, h, key_padding_mask=padding, need_weights=False)[0]
        x = self.norm1(h + attended)
        query = self.seed.expand(len(tokens), -1, -1)
        x = self.pma(query, x, x, key_padding_mask=padding, need_weights=False)[0]
        return self.project(x[:, 0])


class ObjectiveSetController(nn.Module):
    def __init__(self):
        super().__init__()
        self.obj_set_encoder = ObjectiveSetEncoder()
        self.body = nn.Sequential(nn.Linear(49, 32), nn.Tanh(), nn.Linear(32, 22))
        nn.init.normal_(self.body[-1].weight, std=.01)
        nn.init.zeros_(self.body[-1].bias)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, tokens, objective_ids, search, padding=None):
        embedding = self.obj_set_encoder(tokens, objective_ids, padding)
        output = self.body(torch.cat((embedding, search), -1))
        return output[..., :16].softmax(-1), output[..., 16:]

    def parameters_for(self, rows):
        def stack(name):
            return torch.as_tensor(np.stack([row[name] for row in rows]), device=self.device)
        weights, residual = self(stack('tokens'), stack('objective_ids'), stack('search'))
        mode_logits = torch.einsum('be,bem->bm', weights, stack('base_mode')).double()
        mode_logits = mode_logits + .35 * residual[:, :3].double().tanh()
        base = stack('base_ab').double()
        concentration = base.sum(-1)
        w = weights.double()
        center = torch.einsum('be,bem->bm', w, base[..., 0] / concentration)
        concentration = torch.einsum('be,bem->bm', w, concentration).clamp(max=MAX_CONC)
        edge = (1 + 1e-6) / concentration
        # The residual spans the admissible mean interval while keeping both
        # Beta shapes above one and the total concentration at most six.
        center = edge + (1 - 2*edge)*torch.sigmoid(torch.logit(center) + 2.*residual[:, 3:].double().tanh())
        return weights, mode_logits, center*concentration, (1-center)*concentration

    def node_scores(self, rows, weights, actions):
        def stack(name):
            return torch.as_tensor(np.stack([row[name] for row in rows]), device=self.device)
        q = weights.new_tensor([action['q']/row['n'] for row, action in zip(rows, actions)])
        fraction = ((q-.04)/.21).clamp(0.,1.)[:, None, None]
        scores = (1-fraction)*stack('nodes_lo') + fraction*stack('nodes_hi') + stack('node_phys')
        return torch.einsum('be,ben->bn', weights, scores)

    def route_scores(self, logits, weights, route):
        assignment = torch.as_tensor(route['assignment'], device=self.device)
        counts = torch.as_tensor(route['counts'], device=self.device)
        physical = torch.as_tensor(route['expert_route'], device=self.device)
        # Each expert's route score uses its own node means before fusion.
        means = logits.new_zeros((len(weights),len(counts))).scatter_add(
            1, assignment[None].expand(len(weights),-1), logits)/counts
        scales = torch.as_tensor(route['expert_scale'],device=self.device)
        return weights @ (means*scales[:,None] + physical)

    def expert_node_scores(self, row, action):
        f = min(1.,max(0.,(action['q']/row['n']-.04)/.21))
        return torch.as_tensor((1-f)*row['nodes_lo']+f*row['nodes_hi']+row['node_phys'],
                               device=self.device)

    def micro_terms(self, logits, weights, rows, actions):
        results = [None]*len(rows)
        entropies = [None]*len(rows)
        groups = defaultdict(list)
        for i, action in enumerate(actions):
            groups[action['mode']].append(i)
        for mode, indices in groups.items():
            if mode == 2:
                for i in indices:
                    scores = self.route_scores(self.expert_node_scores(rows[i],actions[i]),weights[i],rows[i]['route']).double()[None]
                    lp, ent = prefix_terms_torch(scores, [actions[i]['prefix']], torch.ones_like(scores, dtype=torch.bool))
                    results[i], entropies[i] = lp[0], ent[0]
                continue
            scores = logits[indices].double()
            supports = torch.ones_like(scores, dtype=torch.bool)
            prefixes = [actions[i]['prefix'] for i in indices]
            anchor_lp = scores.new_zeros(len(indices))
            anchor_ent = scores.new_zeros(len(indices))
            if mode == 0:
                anchors = torch.tensor([actions[i]['anchor'] for i in indices], device=self.device)
                dist = torch.distributions.Categorical(logits=scores)
                anchor_lp, anchor_ent = dist.log_prob(anchors), dist.entropy()
                supports.zero_()
                for slot, i in enumerate(indices):
                    supports[slot, actions[i]['support']] = True
            lp, ent = prefix_terms_torch(scores, prefixes, supports)
            for slot, i in enumerate(indices):
                results[i], entropies[i] = lp[slot]+anchor_lp[slot], ent[slot]+anchor_ent[slot]
        return torch.stack(results), torch.stack(entropies)

    def evaluate_actions(self, rows):
        weights, mode_logits, a, b = self.parameters_for(rows)
        actions = [row['action'] for row in rows]
        mode = torch.tensor([x['mode'] for x in actions], device=self.device)
        u = torch.tensor([x['u'] for x in actions], dtype=torch.float64, device=self.device)
        node = self.node_scores(rows, weights, actions)
        modes = torch.distributions.Categorical(logits=mode_logits)
        beta = torch.distributions.Beta(a, b)
        indices = torch.arange(len(rows), device=self.device)
        lp_macro = modes.log_prob(mode) + beta.log_prob(u[:, None])[indices, mode]
        lp_micro, micro_entropy = self.micro_terms(node, weights, rows, actions)
        entropy = modes.entropy() + (modes.probs*beta.entropy()).sum(-1) + micro_entropy
        return lp_macro, lp_micro, entropy

    @torch.no_grad()
    def sample(self, rows, rngs, neighbors, record=False):
        weights, mode_logits, a, b = self.parameters_for(rows)
        probs = mode_logits.softmax(-1).cpu().numpy()
        aa, bb = a.cpu().numpy(), b.cpu().numpy()
        actions = []
        for i, rng in enumerate(rngs):
            n = len(rows[i]['physical'])
            mode = int(rng.choice(3, p=probs[i]))
            u = float(np.clip(rng.beta(aa[i, mode], bb[i, mode]), 1e-12, 1-1e-12))
            cap = min(round(.60*n), 150)
            q = q_for_mode(u, mode, n, cap)
            actions.append(dict(mode=mode, mode_name=MODE_NAMES[mode], u=u, q=q, cap=cap))
        logits = self.node_scores(rows, weights, actions)
        for i, (action, rng) in enumerate(zip(actions, rngs)):
            score = logits[i].cpu().numpy()
            q, mode, n = action['q'], action['mode'], len(score)
            if mode == 0:
                probs_anchor = logits[i].double().softmax(-1).cpu().numpy()
                anchor = int(rng.choice(n, p=probs_anchor))
                limit = min(n-1, max(2*(q-1), 16))
                support = [int(c)-1 for c in neighbors[i][anchor+1] if c not in (0, anchor+1)][:limit]
                prefix = top_prefix(score, q-1, rng, support).tolist()
                action.update(anchor=anchor, support=support, prefix=prefix,
                              removed=[anchor+1]+[c+1 for c in prefix])
            elif mode == 1:
                prefix = top_prefix(score, q, rng).tolist()
                action.update(prefix=prefix, removed=[c+1 for c in prefix])
            else:
                route = rows[i]['route']
                route_logits = self.route_scores(self.expert_node_scores(rows[i],action),weights[i],route).cpu().numpy()
                order = top_prefix(route_logits, len(route_logits), rng)
                prefix, removed, _ = select_route_prefix(route['routes'], order, score, q, action['cap'])
                action.update(prefix=prefix, removed=removed)
            assert len(action['removed']) == q
        if record:
            modes = torch.distributions.Categorical(logits=mode_logits)
            beta = torch.distributions.Beta(a, b)
            mode = torch.tensor([x['mode'] for x in actions], device=self.device)
            u = torch.tensor([x['u'] for x in actions], device=self.device, dtype=torch.float64)
            macro = modes.log_prob(mode)+beta.log_prob(u[:, None])[torch.arange(len(rows),device=self.device),mode]
            micro, _ = self.micro_terms(logits, weights, rows, actions)
            for row, action, lp_macro, lp_micro in zip(rows, actions, macro.tolist(), micro.tolist()):
                row.update(action=action, old_macro=lp_macro, old_micro=lp_micro)
        return actions


def group_indices(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['n'], len(row['tokens'])].append(i)
    return groups.values()

def objective_tokens(env, physical, route, *, scalar_only=False):
    ids = list(env.active_objectives)
    current = (env.objectives - env.offset) / env.scales
    gap = (env.objectives - env.dynamic_ideal) / env.scales
    weights = env.preference
    if scalar_only:
        return np.column_stack((current, gap, weights))[ids].astype(np.float32)
    # Pearson correlation of each objective's node-level physical proxy with
    # route cardinality and customer time-window width. Constants map to zero.
    features = np.asarray(physical, dtype=float)
    length = route['counts'][route['assignment']]
    width = np.diff(env.instance.customer_time_windows, axis=1)[:, 0]
    centered = features - features.mean(axis=0)
    def correlation(values):
        values = values.astype(float) - values.mean()
        denom = np.linalg.norm(centered, axis=0) * np.linalg.norm(values)
        return np.divide(values @ centered, denom, out=np.zeros(5), where=denom > 1e-12)
    return np.column_stack((current, gap, weights, weights * gap,
                            correlation(length), correlation(width)))[ids].astype(np.float32)


def summary_for(env, archive):
    from objective_space import dynamic_score
    values = np.asarray([p['objectives'] for p in archive])
    c = env.scalar_context()
    scores = dynamic_score(values, env.preference, c['mins'], c['ranges'],
                           c['physical_reference'], c['physical_scales'],
                           c['penalty'], c['tie_eps'], c['active_objectives'])
    ids = list(env.active_objectives)
    delta = (values[:, ids] - env.objectives[ids]) / env.dynamic_span[ids]
    distance = np.linalg.norm(delta, axis=1)
    other = distance > 1e-10
    return np.asarray([np.tanh(env.score(env.objectives) - scores.min()),
                       np.tanh(distance[other].min() if other.any() else 0.),
                       float(other.any())], dtype=np.float32)



def policy_input(env, physical, route, state, archive, stall, last_repair, *, scalar_only=False):
    n = env.instance.n_customers
    count = len(env.routes)
    load = float(route['demands'].sum())/(count*route['capacity'])
    sd = summary_for(env, archive)
    mean = physical.astype(np.float64).mean(0)-[.12,.08,.25,.05,0.]
    search = np.asarray([np.log(n/150.),(n-150.)/100.,
                         1-2*min(1.,7*(1-state[0])/6),2*min(stall,15)/15.-1,
                         2*state[1]-1,2*(load-.7),(count/n-.12)*10,2*state[-1]-1,
                         *mean,sd[0],sd[1]-.2,sd[2]-1,np.tanh((last_repair-.08)*5)],
                        dtype=np.float32)
    return dict(tokens=objective_tokens(env,physical,route,scalar_only=scalar_only), search=search,
                objective_ids=np.asarray(env.active_objectives, dtype=np.int64),
                physical=physical, route=route, n=n)
