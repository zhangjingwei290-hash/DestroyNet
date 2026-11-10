"""Joint mode/grain PPO with independent actor and critic optimizers."""
import numpy as np
import torch
from v9_policy import GRAIN_SCALE,MAX_CONC
KEYS=('gate_context','expert','batch','local_step','n','u','mode','alpha','beta','mode_logits','base_mode_logits','base_alpha','base_beta','logprob_macro','logprob_micro','global_seconds','last_repair_sec')
def compact(r):return {k:r[k] for k in KEYS}
def distributions(gate,rows,device):
 x=torch.as_tensor(np.stack([r['gate_context'] for r in rows]),device=device,dtype=torch.float32)
 a=torch.as_tensor(np.stack([r['base_alpha'] for r in rows]),device=device,dtype=torch.float64)
 b=torch.as_tensor(np.stack([r['base_beta'] for r in rows]),device=device,dtype=torch.float64)
 y=gate(x).double();base=a/(a+b);c=(a+b).clamp(max=MAX_CONC);lo=(1+1e-6)/c
 center=torch.sigmoid(torch.logit(base)+GRAIN_SCALE*torch.tanh(y[:,3:6])).maximum(lo).minimum(1-lo)
 dist=torch.distributions.Beta(center*c,(1-center)*c)
 modes=torch.distributions.Categorical(logits=torch.as_tensor(np.stack([r['base_mode_logits'] for r in rows]),device=device,dtype=torch.float64)+.35*torch.tanh(y[:,:3]))
 return modes,dist

def terms(gate,rows,device):
 modes,dist=distributions(gate,rows,device)
 old_modes=torch.distributions.Categorical(logits=torch.as_tensor(np.stack([r['mode_logits'] for r in rows]),device=device,dtype=torch.float64))
 ii=torch.arange(len(rows),device=device);mode=torch.tensor([r['mode'] for r in rows],device=device)
 u=torch.tensor([r['u'] for r in rows],device=device,dtype=torch.float64)
 old=torch.distributions.Beta(torch.tensor([r['alpha'] for r in rows],device=device,dtype=torch.float64),torch.tensor([r['beta'] for r in rows],device=device,dtype=torch.float64)).log_prob(u)
 lp=dist.log_prob(u[:,None].expand(-1,3))[ii,mode]
 return (lp-old)+(modes.log_prob(mode)-old_modes.log_prob(mode)),modes.entropy()+(modes.probs*dist.entropy()).sum(-1)

def balanced_batches(rows,rng):
 # Sampling with replacement preserves equal scale totals even with unequal throughput.
 # 512 cannot divide into three equal integers: rotate 170/171/171 each microbatch.
 pools={n:np.asarray([i for i,r in enumerate(rows) if r['n']==n]) for n in (50,150,250)}
 assert all(len(x) for x in pools.values())
 for k in range(int(np.ceil(len(rows)/512))):
  counts=[171,171,171];counts[k%3]=170
  ids=np.concatenate([rng.choice(pools[n],size=c,replace=True) for n,c in zip((50,150,250),counts)])
  rng.shuffle(ids);yield ids

def update(gate,critic,gate_opt,critic_opt,rows,device='cuda',seed=20261107):
 from opportunity import step_stage_balanced_advantages
 assert not ({id(p) for g in gate_opt.param_groups for p in g['params']} & {id(p) for g in critic_opt.param_groups for p in g['params']})
 x=torch.tensor(np.stack([r['gate_context'] for r in rows]),device=device,dtype=torch.float32)
 target=torch.tensor([r['session_return'] for r in rows],device=device,dtype=torch.float32)
 assert torch.isfinite(target).all()
 strata={(r['n'],r['stage'],r['expert']) for r in rows};assert len(strata)==144
 counts={key:sum((r['n'],r['stage'],r['expert'])==key for r in rows) for key in strata}
 w=torch.tensor([1/(144*counts[(r['n'],r['stage'],r['expert'])]) for r in rows],device=device)
 # The balanced sampler changes the scale sampling probability from N_n/N to 1/3.
 # Importance correction recovers the requested 144-layer objective.
 scale_count={n:sum(r['n']==n for r in rows) for n in (50,150,250)}
 iw=w*torch.tensor([3*scale_count[r['n']]/len(rows) for r in rows],device=device)
 rng=np.random.default_rng(seed);critic_stats=[]
 for epoch in range(10):
  losses=[]
  for idx in balanced_batches(rows,rng):
   ii=torch.as_tensor(idx,device=device);wb=iw[ii]/iw[ii].sum();critic_opt.zero_grad(set_to_none=True)
   loss=((critic(x[ii]).squeeze(-1)-target[ii]).square()*wb).sum();loss.backward()
   torch.nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True);critic_opt.step();losses.append(float(loss.detach()))
  critic_stats.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),optimizer_steps=len(losses)))
 with torch.no_grad():adv=step_stage_balanced_advantages(target,critic(x).squeeze(-1),[r['n'] for r in rows],[r['stage'] for r in rows],[r['local_step'] for r in rows])
 stats=[]
 for epoch in range(6):
  losses=[];grads=[]
  for idx in balanced_batches(rows,rng):
   ii=torch.as_tensor(idx,device=device);batch=[rows[i] for i in idx];wb=iw[ii]/iw[ii].sum()
   gate_opt.zero_grad(set_to_none=True);lr,entropy=terms(gate,batch,device);ratio=lr.exp();aa=adv[ii]
   loss=((-torch.minimum(ratio*aa,ratio.clamp(.8,1.2)*aa)-.001*entropy)*wb).sum();loss.backward()
   grad=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True);gate_opt.step()
   losses.append(float(loss.detach()));grads.append(float(grad))
  with torch.no_grad():
   ll=torch.cat([terms(gate,rows[s:s+512],device)[0] for s in range(0,len(rows),512)])
  kl=float(.5*ll.square().mean());assert np.isfinite(kl)
  stats.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),grad_norm=float(np.mean(grads)),optimizer_steps=len(losses),approx_kl=kl,clip_fraction=float((ll.exp().sub(1).abs()>.2).float().mean())))
  if kl>.035:break
 return dict(actions=len(rows),critic_epochs=critic_stats,epochs=stats,ppo_epochs_completed=len(stats),kl_early_stop=kl>.035,gate_lr=gate_opt.param_groups[0]['lr'],critic_lr=critic_opt.param_groups[0]['lr'],optimizer_steps=sum(s['optimizer_steps'] for s in stats),microbatch=512,entropy_coefficient=.001,scales=[dict(n=n,count=scale_count[n],weight=float(w[[i for i,r in enumerate(rows) if r['n']==n]].sum())) for n in scale_count])
