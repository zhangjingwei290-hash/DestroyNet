"""V12 technical smoke; no formal experiment dispatch."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,sys,copy
import numpy as np
import torch,psutil
from runner import R,run,write,manifest
from v9_policy import Controller,q_bounds,q_for_mode,select_route_prefix,coupled_repair_probabilities
from gate_ppo import terms,update,distributions
from opportunity import causal_returns

def main():
 psutil.Process().cpu_affinity([6,7]);torch.set_num_threads(1);torch.manual_seed(20261107)
 gate=Controller().cuda()
 with torch.no_grad():gate.body[-1].weight.zero_();gate.body[-1].bias.zero_()
 (R/'checkpoints').mkdir(exist_ok=True)
 if '--checks-only' not in sys.argv:torch.save(gate.state_dict(),R/'checkpoints/initial.pt');manifest()
 else:gate.load_state_dict(torch.load(R/'checkpoints/initial.pt',weights_only=True))
 for n in (50,150,250):
  for mode in range(3):
   lo,hi=q_bounds(mode,n,min(round(.6*n),150));assert q_for_mode(0,mode,n,150)==lo and q_for_mode(1,mode,n,150)==hi
 assert select_route_prefix([[1,2,3,4]],[0],[0,3,2,1],2,30)[1]==[2,3]
 for n in (50,150,250):
  small=coupled_repair_probabilities(3,n,[1]*4);large=coupled_repair_probabilities(round(.2*n),n,[1]*4)
  assert small[1]==large[1]==0 and small[3]>small[0] and large[0]>large[2]
 # Exhaustive accept/reject patterns verify the finite seven-step return.
 for mask in range(128):
  sample=[dict(step_gain=(t+1)*.001,hist_bonus=.005 if t==6 else 0.,step_rate=.01,step_seconds=.2,accepted=bool(mask&(1<<t))) for t in range(7)]
  causal_returns(sample)
  for t in range(7):
   expected=0.;factor=1.
   for j in range(t,7):
    r=sample[j];expected+=factor*(r['step_gain']+r['hist_bonus']-r['step_rate']*r['step_seconds'])
    factor*=.6*int(r['accepted'])
   assert abs(sample[t]['session_return']-expected)<1e-12
 receipts=[];allrows=[]
 for n in (50,150,250):
  root=R/f'smoke/N{n}'
  if '--checks-only' in sys.argv:
   assert json.loads((root/'analysis/AUDIT.json').read_text())['passed']
   rec={'path':str(root/'results/gate_trained.json')}
  else:rec=run(f'v5p_train_{n}_d0_tw0_0',20261107,8 if n==250 else 3,R/'checkpoints/initial.pt',root,'fit',True)
  d=json.loads(Path(rec['path']).read_text());rows=torch.load(root/'session_rollout.pt',weights_only=False)['rows'];groups={}
  for row in rows:groups.setdefault((row['batch'],row['expert']),[]).append(row)
  errors=[]
  for group in groups.values():
   group.sort(key=lambda a:a['local_step']);assert len(group)==7 and [r['local_step'] for r in group]==list(range(7))
   total=0.
   for r in reversed(group):
    total=r['step_gain']+r['hist_bonus']-r['step_rate']*r['step_seconds']+(.6*total if r['accepted'] else 0.)
    errors.append(abs(total-r['session_return']))
  assert all(r['repair']!='noisy_greedy' for r in d['records'])
  prob_rows=rows or torch.load(root/'session_rollout.pt',weights_only=False)['full_replay_proof']
  assert prob_rows
  lr,_=terms(gate,prob_rows,'cuda')
  error=float(lr.detach().abs().max());assert error<1e-6 and max(errors,default=0)<1e-12
  allrows.extend(rows)
  receipts.append(dict(n=n,actions=len(d['records']),complete_sessions=len(groups),return_error=max(errors,default=0),logratio_error=error,physical_audit_passed=bool(groups) and d['physical_audit_passed'],repair_counts={name:sum(r['repair']==name for r in d['records']) for name in ('greedy','noisy_greedy','regret2','regret3')},online_complete_session_coverage=bool(groups),passed=bool(groups) and d['physical_audit_passed']))
 # Synthetic balanced update checks optimizer numerics without formal training.
 panel=[]
 for n in (50,150,250):
  pool=[r for r in allrows if r['n']==n] or allrows
  assert pool
  for stage in range(3):
   for expert in range(16):
    for step in range(7):
     r=copy.deepcopy(pool[(expert*7+step)%len(pool)]);r.update(n=n,stage=stage,expert=expert,local_step=step);panel.append(r)
 critic=torch.nn.Sequential(torch.nn.Linear(22,32),torch.nn.Tanh(),torch.nn.Linear(32,1)).cuda()
 gate_opt=torch.optim.Adam(gate.parameters(),lr=2.5e-3)
 critic_opt=torch.optim.Adam(critic.parameters(),lr=5e-3)
 lr,entropy=terms(gate,panel,'cuda')
 (-lr*torch.linspace(-1,1,len(panel),device='cuda')-.01*entropy).mean().backward()
 grad=gate.body[-1].weight.grad.abs().sum(1).detach().cpu().tolist()
 assert all(np.isfinite(x) and x>0 for x in grad)
 gate_opt.zero_grad()
 result=update(gate,critic,gate_opt,critic_opt,panel)
 write(R/'SMOKE.json',dict(passed=all(r['passed'] for r in receipts),formal_training_started=False,cases=receipts,synthetic_balanced_update=result,initial_gate_saved_before_update=True,controller_output_gradients=grad,online_coverage_complete=all(r['online_complete_session_coverage'] for r in receipts),synthetic_update_only=True,acceptance_patterns_checked=128))
 from grain_diagnosis import diagnose_smoke
 diagnose_smoke(R)
 print(json.dumps(receipts),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  write(R/'SMOKE.json',dict(passed=False,formal_training_started=False,error=repr(exc)));raise
