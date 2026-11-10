from pathlib import Path
import numpy as np
import torch
from gate_ppo import distributions
from v9_policy import Controller

def response(gate,rows):
    changes={'scale':(slice(0,2),[[-np.log(3),-1],[0,0],[np.log(250/150),1]]),'time_remaining':(12,[-1,1]),'stagnation':(8,[-1,1]),'archive':(18,[0,1])}
    result={}
    with torch.no_grad():
        for name,(idx,values) in changes.items():
            predictions=[]
            for val in values:
                panel=[]
                for row in rows:
                    x=row['gate_context'].copy();x[idx]=val
                    panel.append(dict(row,gate_context=x))
                modes,beta=distributions(gate,panel,'cuda')
                predictions.append((modes.probs*beta.mean).sum(-1).cpu().numpy())
            result[name]=float(np.median(np.ptp(predictions,axis=0)))
    return result

def diagnose_training(root):
    from runner import write
    rows=[]
    for path in sorted((root/'training/cycle6').glob('N*/session_rollout.pt')):
        data=torch.load(path,map_location='cpu',weights_only=False)['rows'];rows.extend(data[::max(1,len(data)//144)])
    gate=Controller().cuda();out={}
    for checkpoint in ('initial','cycle_3','cycle_6'):
        gate.load_state_dict(torch.load(root/f'checkpoints/{checkpoint}.pt',weights_only=True))
        out[checkpoint]=response(gate,rows)
    write(root/'GRAIN_DIAGNOSIS.json',dict(rows=len(rows),median_expected_u_range=out))


def diagnose_smoke(root):
    import json
    from runner import write
    output=[]
    for n in (50,150,250):
        data=json.loads((root/f'smoke/N{n}/results/gate_trained.json').read_text())
        for step in range(1,8):
            rows=[r for r in data['records'] if r['step']==step]
            ratios=[r['q']/n for r in rows]
            output.append(dict(n=n,step=step,actions=len(rows),mean_q=float(np.mean([r['q'] for r in rows])) if rows else None,mean_ratio=float(np.mean(ratios)) if rows else None,fraction_below_20=float(np.mean(np.asarray(ratios)<.20)) if rows else None,fraction_above_35=float(np.mean(np.asarray(ratios)>.35)) if rows else None,repair_counts={name:sum(r['repair']==name for r in rows) for name in ('greedy','noisy_greedy','regret2','regret3')}))
    write(root/'GRAIN_DIAGNOSIS.json',dict(scope='Untrained three-second technical smoke; observed actions only',rows=output))

def diagnose_tests(root,records):
    import json,csv
    from runner import write
    allrows=[]
    for rec in records:
        data=json.loads(Path(rec['path']).read_text())
        allrows.extend(dict(r,n=rec['n'],method=rec['method'],iid=rec['iid'],seed=rec['seed']) for r in data['records'])
    groups=[];stall=[]
    def metrics(rr):
        q=np.array([r['q']/r['n'] for r in rr])
        return dict(actions=len(rr),mean_q_ratio=float(q.mean()) if len(q) else None,median_q_ratio=float(np.median(q)) if len(q) else None,p10=float(np.quantile(q,.1)) if len(q) else None,p90=float(np.quantile(q,.9)) if len(q) else None,fraction_below20=float(np.mean(q<.2)) if len(q) else None,fraction_above35=float(np.mean(q>.35)) if len(q) else None,**{name:sum(r['repair']==name for r in rr) for name in ('greedy','regret2','regret3','noisy_greedy')})
    for method in ('v12_c4','v12_conv'):
        for n in (50,150,250):
            for step in range(1,8):groups.append(dict(method=method,n=n,step=step,**metrics([r for r in allrows if r['method']==method and r['n']==n and r['step']==step])))
            for low,high in ((0,0),(1,2),(3,1000000000)):
                rr=[r for r in allrows if r['method']==method and r['n']==n and low<=r['direction_stall']<=high]
                stall.append(dict(method=method,n=n,stall_range=f'{low}..{high}',**metrics(rr)))
    write(root/'GRAIN_DIAGNOSIS.json',dict(scope='Observed test actions; observational stall association, not controlled causality',scale_step=groups,stall=stall))
    for name,data in [('grain_scale_step',groups),('grain_stall',stall)]:
        with (root/f'analysis/{name}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    text='# V12粒度与修复行为\n\n统计两组权重各27次测试的实际动作。停滞分组是观察性关联；不同分组的状态组成可能不同。协同修复概率由指定规则与自适应权重共同决定。\n\n|权重|规模|步|动作数|平均q/N|<20%|>35%|greedy|regret2|regret3|noisy|\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in groups:text+='|'+'|'.join(str(r[k]) for k in ('method','n','step','actions','mean_q_ratio','fraction_below20','fraction_above35','greedy','regret2','regret3','noisy_greedy'))+'|\n'
    text+='\n停滞分组见grain_stall.csv；分位数见grain_scale_step.csv。\n';(root/'analysis/GRAIN_BEHAVIOR.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    from pathlib import Path
    import json
    root=Path(__file__).resolve().parent.parent
    records=json.loads((root/'v12_c4_completed.json').read_text())+json.loads((root/'v12_conv_completed.json').read_text())
    diagnose_tests(root,records)
