"""Synthetic PPO and deployed NumPy-head checks; no formal experiment dispatch."""
from pathlib import Path
import os,sys,json,time
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,torch,psutil
psutil.Process().cpu_affinity([6,7]);torch.set_num_threads(1);torch.manual_seed(20261105)
R=Path(__file__).resolve().parent.parent
F=Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')
sys.path.extend([str(F/'evaluation_source/stage2_repo'),str(F/'evaluation_source')])
from v9_policy import Controller,NumpyController,CONTEXT_FIELDS,q_bounds
from network import NewHead
from aligned_cpu import CpuHead
from gate_ppo import terms,update,distributions
from opportunity import attributed_seconds
from grain_diagnosis import response
from scipy.special import betaln,logsumexp
start=time.perf_counter();rng=np.random.default_rng(20261105)
g=Controller().cuda()
with torch.no_grad():g.body[2].weight.zero_();g.body[2].bias.zero_()
torch.save(g.state_dict(),R/'checkpoints/initial.pt')
g.load_state_dict(torch.load(R/'checkpoints/initial.pt',weights_only=True))
sd=torch.load(F/'checkpoints/direction_00.pt',map_location='cpu',weights_only=False)['model']
class Frozen:
 stall_gate=g
 def state_dict(self):return sd
head=NewHead(Frozen())
hidden=rng.normal(0,.2,128).astype(np.float32);phys=rng.uniform(0,1,15).astype(np.float32);raw=rng.uniform(0,1,45).astype(np.float32);dyn=np.zeros(2,np.float32)
# Real inherited head parameters, synthetic contexts and all three sampled modes.
base=CpuHead.outputs(head,hidden,phys,raw,150,dyn)
rows=[]
for n in (50,150,250):
 for stage in range(3):
  for expert in range(16):
   for j in range(20):
    x=rng.uniform(-1,1,len(CONTEXT_FIELDS)).astype(np.float32);m=j%3;u=float(rng.uniform(.15,.85))
    x[:2]=[np.log(n/150.),(n-150)/100];x[12]=1-2*(stage+rng.random())/3
    x[7]=1-(j%5)/2;x[8]=rng.choice([-1.,1.]);x[18]=rng.choice([0.,1.])
    head.gate_context=x;mode,a,b,_=head.outputs(hidden,phys,raw,n,dyn)
    rows.append(dict(gate_context=x,n=n,stage=stage,expert=expert,mode=m,u=u,base_alpha=head.base_alpha.copy(),base_beta=head.base_beta.copy(),base_mode_logits=head.base_mode_logits.copy(),mode_logits=mode,alpha=float(a[m]),beta=float(b[m]),session_return=float((m-1)*.1+(u-.5)*.2)))
lr,_=terms(g,rows,'cuda');zero=float(lr.detach().abs().max());print('zero',zero,flush=True)
assert zero==0.,zero
# Nonzero parameters, including independent shifts of opposite signs.
with torch.no_grad():
 g.body[0].weight.normal_(0,.15);g.body[0].bias.normal_(0,.03);g.body[2].weight.normal_(0,.04);g.body[2].bias.copy_(torch.tensor([.1,-.2,.3,-.4,.2,.5],device='cuda'))
head.numpy_gate=NumpyController(g);checks=[]
for row in rows[:192]:
 head.gate_context=row['gate_context'];mode,a,b,_=head.outputs(hidden,phys,raw,row['n'],dyn)
 row.update(mode_logits=mode,alpha=float(a[row['mode']]),beta=float(b[row['mode']]))
 checks.append((mode,a,b))
rr=rows[:192];x=torch.tensor(np.stack([r['gate_context'] for r in rr]),device='cuda')
with torch.no_grad():
 y=g(x).double();modes,dist=distributions(g,rr,'cuda')
 pm=torch.tensor(np.stack([r['base_mode_logits'] for r in rr]),device='cuda',dtype=torch.float64)+y[:,:3];pa=dist.concentration1;pb=dist.concentration0
 errs={k:float(np.max(np.abs(t.cpu().numpy()-np.stack([v[i] for v in checks])))) for i,(k,t) in enumerate([('mode_logits',pm),('alpha',pa),('beta',pb)])}
 u=torch.tensor([r['u'] for r in rr],device='cuda',dtype=torch.float64)[:,None];lp=torch.distributions.Beta(pa,pb).log_prob(u)+torch.log_softmax(pm,-1)
 am=np.stack([v[1] for v in checks]);bm=np.stack([v[2] for v in checks]);mm=np.stack([v[0] for v in checks]).astype(float);uu=u.cpu().numpy().astype(float)
 lpn=(am.astype(float)-1)*np.log(uu)+(bm.astype(float)-1)*np.log1p(-uu)-betaln(am.astype(float),bm.astype(float))+mm-logsumexp(mm,axis=1,keepdims=True)
 errs['log_prob']=float(np.max(np.abs(lp.cpu().numpy()-lpn)))
 lr,ent=terms(g,rr,'cuda');errs['terms_logratio']=float(lr.abs().max())
print('errors',errs,flush=True);assert max(errs.values())<1e-6,errs
lr,ent=terms(g,rr,'cuda')
loss=-(lr*torch.linspace(-1,1,len(rr),device='cuda')).mean()-.01*ent.mean();loss.backward();gradient=g.body[2].weight.grad.norm(dim=1).cpu().tolist();assert all(v>0 for v in gradient)
g.load_state_dict(torch.load(R/'checkpoints/initial.pt',weights_only=False));head.numpy_gate=NumpyController(g)
for r in rows:
 head.gate_context=r['gate_context'];m,a,b,_=head.outputs(hidden,phys,raw,r['n'],dyn);r.update(mode_logits=m,alpha=float(a[r['mode']]),beta=float(b[r['mode']]))
critic=torch.nn.Sequential(torch.nn.Linear(len(CONTEXT_FIELDS),32),torch.nn.Tanh(),torch.nn.Linear(32,1)).cuda();opt=torch.optim.Adam(list(g.parameters())+list(critic.parameters()),lr=1e-3)
stats=[]
for cycle in range(6):
 head.numpy_gate=NumpyController(g)
 for row in rows:
  head.gate_context=x=row['gate_context']
  logits,a,b,_=head.outputs(hidden,phys,raw,row['n'],dyn)
  prob=np.exp(logits-logits.max());m=int(rng.choice(3,p=prob/prob.sum()));u=rng.beta(a[m],b[m])
  signal=x[12]+x[8]+x[7]-.9*x[1]+2*(x[18]-.5)
  row.update(mode=m,u=u,alpha=float(a[m]),beta=float(b[m]),mode_logits=logits,session_return=float((u-.5)*signal))
 stats.append(update(g,critic,opt,rows,seed=20261105+cycle))
resp=response(g,rows[::20]);cost=attributed_seconds(.17,[.005,.15]);assert np.isclose(cost.mean(),.17) and cost[0]<cost[1]
result=dict(passed=min(resp.values())>.02,median_expected_u_range=resp,numerical_errors=errs,initial_logratio=zero,gradient_norms=gradient,wave_costs=cost.tolist(),wave_mean=cost.mean(),synthetic_cycles=6,optimizer_steps=[v['optimizer_steps'] for v in stats])
(R/'PPO_SMOKE.json').write_text(json.dumps(result,indent=2));print(result)
