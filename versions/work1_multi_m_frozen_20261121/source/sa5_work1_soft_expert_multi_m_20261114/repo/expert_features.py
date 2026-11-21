"""Float32 CPU current-state q head and exact auxiliary-action density."""
import math,time
import numpy as np
from stage1_mechanisms import normalize_physical

def struct_state(phys):
    # Stable nonlearned reductions; neural matrices and returned features remainFP32.
    phys=np.asarray(phys,dtype=np.float64)
    mean=phys.mean(0);sigma=phys.std(0)
    cv=np.clip(sigma/np.maximum(np.abs(phys).mean(0),1e-4),0.,4.)/4.
    peak=np.clip((phys.max(0)-mean)/np.maximum(sigma,1e-4),0.,6.)/6.
    k=max(1,len(phys)//10)
    top=np.partition(phys,len(phys)-k,axis=0)[-k:]
    share=np.clip(np.abs(top).sum(0)/np.maximum(np.abs(phys).sum(0),1e-4),0.,1.)
    return np.concatenate((cv,peak,share)).astype(np.float32)

import torch
from solver.model import Policy
from settings import F


class FrozenExperts:
    """One pretrained encoder and all 16 fixed directional expert heads."""
    def __init__(self, cfg):
        models = []
        for k in range(16):
            model = Policy(cfg).cuda()
            model.load_state_dict(torch.load(F/f'checkpoints/direction_{k:02d}.pt',
                                             map_location='cuda',weights_only=False)['model'])
            models.append(model.eval().requires_grad_(False))
        self.model = models[0]
        reference = self.model.encoder.state_dict()
        assert all(torch.equal(params[name], value)
                   for other in models[1:] for params in [other.encoder.state_dict()]
                   for name,value in reference.items())
        self.linear_weights = {}
        for name in ('film.0','film.2','heads.0.node.0','heads.0.node.2','context.0',
                     'q_body.0','q_film.0','q_film.2','heads.0.mode_logits',
                     'heads.0.q_mu','heads.0.q_kappa'):
            layers = [model.get_submodule(name) for model in models]
            self.linear_weights[name] = (torch.stack([x.weight for x in layers]),
                                         torch.stack([x.bias for x in layers]))
        self.norms = {}
        for name in ('q_history_norm','q_body.1'):
            layers = [model.get_submodule(name) for model in models]
            self.norms[name] = (torch.stack([x.weight for x in layers]),
                                torch.stack([x.bias for x in layers]),layers[0].eps)
        self.physical = torch.stack([m.heads[0].physical_bilinear for m in models])
        self.route = torch.stack([m.heads[0].route_bilinear for m in models])
        self.route_scale = torch.stack([m.heads[0].route_score_scale for m in models]).cpu().numpy()

    def linear(self, x, name):
        w,b = self.linear_weights[name]
        return torch.einsum('be...i,eoi->be...o', x,w) + b.reshape((1,16)+(1,)*(x.ndim-3)+(b.shape[-1],))

    def norm(self,x,name):
        weight,bias,eps = self.norms[name]
        return torch.nn.functional.layer_norm(x,(x.shape[-1],),eps=eps)*weight+bias

    @torch.no_grad()
    def fill(self, observations, rows, preferences, dynamics):
        hidden, nodes, _, raw = self.model.encode(observations)
        physical = [r['physical'] for r in rows]
        E = lambda x: x[:,None].expand(-1,16,*x.shape[1:])
        b,n = nodes.shape[:2]
        raw_e = E(raw)
        state = torch.cat((raw.new_tensor(np.stack([struct_state(p) for p in physical])),
                           raw[:,:5],raw[:,11:18],
                           raw.new_full((b,1),math.log(n/50.)),raw.new_full((b,1),10./n),
                           raw[:,19:20],raw[:,14:15],raw.new_tensor(np.asarray(dynamics))),-1)
        context = self.linear(raw_e,'context.0').tanh()
        h = self.norm(E(hidden),'q_history_norm')
        q = self.norm(self.linear(torch.cat((h,context,E(state)),-1),'q_body.0'),'q_body.1')
        gamma,bias = self.linear(torch.nn.functional.elu(self.linear(E(state),'q_film.0')),'q_film.2').chunk(2,-1)
        q = ((1+gamma)*torch.nn.functional.elu(q)+bias).tanh()
        mode = self.linear(q,'heads.0.mode_logits')
        mu = .02+.96*self.linear(q,'heads.0.q_mu').sigmoid()
        kappa = 2.+18.*self.linear(q,'heads.0.q_kappa').sigmoid()
        ab = torch.stack((1+mu*kappa,1+(1-mu)*kappa),-1)
        output = []
        for frac in (.04,.25):
            inp = torch.cat((raw[:,:5],raw.new_full((b,1),frac),raw[:,14:15]),-1)
            gamma,beta = self.linear(torch.nn.functional.elu(self.linear(E(inp),'film.0')),'film.2').chunk(2,-1)
            value = ((1+gamma[:,:,None])*E(nodes)+beta[:,:,None]).tanh()
            value = torch.nn.functional.elu(self.linear(value,'heads.0.node.0'))
            output.append(self.linear(value,'heads.0.node.2').squeeze(-1))
        preference = raw.new_tensor(np.asarray(preferences))
        pw = torch.einsum('bi,eij->bej',preference,self.physical)
        normalized = raw.new_tensor(np.stack([normalize_physical(p) for p in physical]))
        node_phys = torch.einsum('bnj,bej->ben',normalized,pw)
        rw = torch.einsum('bi,eij->bej',preference,self.route)
        for i,(row,base,params,lo,hi,phys,route_weight) in enumerate(zip(rows, mode.cpu().numpy(),
                ab.cpu().numpy(),output[0].cpu().numpy(),output[1].cpu().numpy(),
                node_phys.cpu().numpy(),rw.cpu().numpy())):
            route=row['route']
            row.update(base_mode=base,base_ab=params,nodes_lo=lo,nodes_hi=hi,node_phys=phys)
            row['route'] = dict(assignment=route['assignment'],counts=route['counts'],
                                routes=route['routes'],expert_route=route_weight @ route['normalized'].T,
                                expert_scale=self.route_scale)
        return hidden.cpu()
