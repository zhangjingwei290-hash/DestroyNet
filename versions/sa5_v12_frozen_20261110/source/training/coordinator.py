"""V12 smoke, joint adaptive training, two frozen-checkpoint test panels."""
from pathlib import Path
import os,sys,json,time,math,shutil,traceback,subprocess
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'repo'))
from runner import F,write,run,manifest
MIN_CYCLES=8;MAX_CYCLES=12

def controls():
 old=R.parent/'sa5_v8_numpy_gate_9iid3seed_20261105'
 records=[]
 for name,path,key in [('roulette',old/'BASELINE_REUSE.json','roulette'),('v8',old/'v8_completed.json',None),('v9',R.parent/'sa5_v9_scale_preference_20261105/v9_completed.json',None),('v11',R.parent/'sa5_v11_adaptive_grain_20261106/v11_completed.json',None)]:
  data=json.loads(path.read_text());data=data[key] if key else data
  assert len(data)==27
  for row in data:
   assert Path(row['path']).exists();records.append(dict(row,method=name))
 plan=json.loads((old/'plan.json').read_text());expected={(iid,seed) for iid in plan['test_ids'] for seed in (20261104,20261105,20261106)}
 for name in ('roulette','v8','v9','v11'):assert {(r['iid'],r['seed']) for r in records if r['method']==name}==expected
 return records,plan

def panel_from(rows):
 import numpy as np
 rng=np.random.default_rng(20261107);panel=[]
 for n in (50,150,250):
  for stage in range(3):
   for step in range(7):
    rr=[r for r in rows if (r['n'],r['stage'],r['local_step'])==(n,stage,step)];assert rr,(n,stage,step)
    for expert in range(16):
     pool=[r for r in rr if r['expert']==expert];assert pool,('Reference panel missing expert',n,stage,step,expert)
     panel.append(pool[int(rng.integers(len(pool)))])
 return panel

def train():
 import torch,numpy as np
 from v9_policy import Controller,CONTEXT_FIELDS
 from gate_ppo import update,terms,distributions
 torch.set_num_threads(1);torch.manual_seed(20261107)
 gate=Controller().cuda();gate.load_state_dict(torch.load(R/'checkpoints/initial.pt',weights_only=True))
 critic=torch.nn.Sequential(torch.nn.Linear(len(CONTEXT_FIELDS),32),torch.nn.Tanh(),torch.nn.Linear(32,1)).cuda()
 gate_opt=torch.optim.Adam(gate.parameters(),lr=.0025);critic_opt=torch.optim.Adam(critic.parameters(),lr=.005)
 rng=np.random.default_rng(20261107);fit=sorted((F/'data/fit').glob('*.json'));assert len(fit)==180
 pools={n:[p.stem for p in fit if json.loads(p.read_text())['n_customers']==n] for n in (50,150,250)}
 chosen={n:rng.choice(ids,12,replace=False).tolist() for n,ids in pools.items()};write(R/'TRAIN_SELECTION.json',dict(pool=180,per_scale=12,sampled=chosen,seed=20261107))
 history=[];current=R/'checkpoints/initial.pt';stable=0;ref=None;prev_u=prev_p=None
 def predict():
  with torch.no_grad():
   mode,beta=distributions(gate,ref,'cuda');return (mode.probs*beta.mean).sum(-1).cpu(),mode.probs.cpu()
 for cycle in range(1,MAX_CYCLES+1):
  rows=[];observed=[]
  for n in (50,150,250):
   iid=chosen[n][cycle-1];root=R/f'training/cycle{cycle}/N{n}'
   write(R/'progress.json',dict(phase='training_collection',cycle=cycle,min_cycles=8,max_cycles=12,n=n,iid=iid,seconds=180))
   rec=run(iid,20261107+cycle,180,current,root,'fit',True)
   rows.extend(torch.load(root/'session_rollout.pt',weights_only=False)['rows'])
   d=json.loads(Path(rec['path']).read_text());observed.extend(dict(r,n=n) for r in d['records'])
  if ref is None:
   ref=panel_from(rows);torch.save(ref,R/'ref_panel.pt');prev_u,prev_p=predict()
  with torch.no_grad():err=max(float(terms(gate,rows[s:s+512],'cuda')[0].abs().max()) for s in range(0,len(rows),512))
  assert err<1e-6,err
  lr=.0008+.5*(.0025-.0008)*(1+math.cos(math.pi*(cycle-1)/11))
  for group in gate_opt.param_groups:group['lr']=lr
  write(R/'progress.json',dict(phase='joint_update',cycle=cycle,actions=len(rows),critic_epochs=10,max_ppo_epochs=6))
  stat=update(gate,critic,gate_opt,critic_opt,rows,seed=20261107+cycle)
  u,p=predict();du=float((u-prev_u).abs().mean());dm=float((p-prev_p).abs().mean());stable=stable+1 if du<.008 and dm<.008 else 0;prev_u,prev_p=u,p
  ratios=np.array([r['q']/r['n'] for r in observed]);q1=[r['q']/r['n'] for r in observed if r['step']==1];q7=[r['q']/r['n'] for r in observed if r['step']==7]
  stat.update(cycle=cycle,delta_u=du,delta_mode=dm,stable_cycles=stable,behavior_logratio_error=err,fraction_below_20=float(np.mean(ratios<.2)),fraction_above_35=float(np.mean(ratios>.35)),step1_vs_step7_gap=float(np.mean(q1)-np.mean(q7)),per_scale=[dict(n=n,mean_q_ratio=float(np.mean([r['q']/n for r in observed if r['n']==n]))) for n in (50,150,250)])
  current=R/f'checkpoints/cycle_{cycle}.pt';torch.save(gate.state_dict(),current)
  torch.save(dict(gate=gate.state_dict(),critic=critic.state_dict(),gate_optimizer=gate_opt.state_dict(),critic_optimizer=critic_opt.state_dict(),cycle=cycle),R/f'checkpoints/trainer_{cycle}.pt')
  history.append(stat);write(R/'training_history.json',history)
  if cycle>=MIN_CYCLES and stable>=2:break
 converged=stable>=2;shutil.copyfile(current,R/'checkpoints/v12_converged.pt')
 write(R/'TRAINING_COMPLETE.json',dict(passed=True,cycles=cycle,stability_threshold_met=converged,stop_reason='two_consecutive_stable_cycles' if converged else 'maximum_cycles_reached',effective_sampling_seconds=cycle*540,history=history,ref_panel_size=len(ref),validation_skipped=True))

def evaluate():
 from reports import make_report
 base,plan=controls();new=[]
 for label,filename,checkpoint in [('v12_conv','converged','v12_converged'),('v12_c4','cycle4','cycle_4')]:
  completed=[]
  for iid in plan['test_ids']:
   for seed in (20261104,20261105,20261106):
    write(R/'progress.json',dict(phase='test',method=label,completed=len(completed),method_total=27,total_completed=len(new),total=54,iid=iid,seed=seed))
    rec=run(iid,seed,plan['budgets'][iid],R/f'checkpoints/{checkpoint}.pt',R/f'test/{filename}/{iid}/{seed}','test');rec['method']=label;completed.append(rec);new.append(rec)
    write(R/f'{label}_completed.json',completed)
 write(R/'progress.json',dict(phase='analysis',completed=54,total=54))
 make_report(base+new,R/'analysis','V12 cycle4 / final vs roulette / V8 / V9 / V11')
 from grain_diagnosis import diagnose_tests
 diagnose_tests(R,new)
 assert json.loads((R/'analysis/AUDIT.json').read_text())['passed']
 write(R/'COMPLETE.json',dict(passed=True,new_tests=54,methods=6,report='analysis/REPORT.md',grain='analysis/GRAIN_BEHAVIOR.md'))
 write(R/'progress.json',dict(phase='complete',completed=54,total=54))

def main():
 import psutil
 fd=os.open(R/'claim.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 p=psutil.Process();p.cpu_affinity([6,7]);write(R/'process.json',dict(pid=p.pid,created=p.create_time(),cmd=p.cmdline()))
 controls();write(R/'progress.json',dict(phase='smoke'))
 smoke=json.loads((R/'SMOKE.json').read_text());assert smoke['passed'] and smoke['online_coverage_complete']
 # Freeze all entrypoints and run documentation before formal work.
 manifest();train();evaluate()
if __name__=='__main__':
 try:main()
 except BaseException:
  write(R/'FAILURE.json',dict(time=time.time(),error=traceback.format_exc()));raise
