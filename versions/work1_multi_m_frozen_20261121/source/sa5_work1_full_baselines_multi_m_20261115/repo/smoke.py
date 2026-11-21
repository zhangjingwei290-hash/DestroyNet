"""Integration acceptance for the six-method benchmark."""
import csv
import os
import sys
import traceback

from settings import GOALS, NEW_TEST_METHODS, REUSED_METHODS, ROOT, SCALES, SOURCE, TEST_SEEDS, THREAD_ENV, WORK1, dump, read

os.environ.update(THREAD_ENV)
sys.path.extend((str(SOURCE/'stage2_repo'), str(SOURCE)))

import numpy as np
import psutil
import torch

from dr_alns import DRALNSController, UniformExpertController
from gate_ppo import Critic, actor_step
from network import group_indices
from solver.config import q_values
from reports import cross_summary, report_dimension
from reuse_work1 import audit_source, check_common_initial, read_results, report_input, validate_source
from runner import run_case


def check_policy(model):
    maximum = 0.
    critic = Critic(expert_priors=False).to(model.device).eval()
    for m in GOALS:
        tokens = torch.randn(8,m,6,device=model.device)
        ids = torch.tensor(GOALS[m],device=model.device).expand(8,-1)
        search = torch.randn(8,17,device=model.device)
        perm = torch.randperm(m,device=model.device)
        actual = model(tokens,ids,search)
        reordered = model(tokens[:,perm],ids[:,perm],search)
        torch.testing.assert_close(actual,reordered,atol=0.,rtol=0.)
        changed = tokens.clone()
        changed[..., 3:] = torch.randn_like(changed[..., 3:])
        torch.testing.assert_close(actual,model(changed,ids,search),atol=0.,rtol=0.)
        def rows(values, slots):
            return [dict(n=150,tokens=t,objective_ids=i,search=x)
                    for t,i,x in zip(values.cpu().numpy(),slots.cpu().numpy(),search.cpu().numpy())]
        torch.testing.assert_close(critic(rows(tokens,ids)), critic(rows(changed[:,perm],ids[:,perm])),
                                   atol=0.,rtol=0.)
        maximum = max(maximum,float((actual-reordered).detach().abs().max()))
        uniform = UniformExpertController().to(model.device)
        weights,residual = uniform(tokens,ids,search)
        assert torch.all(weights==1/16) and not torch.any(residual)
    return maximum


def probe(model, checkpoint, root):
    iid = 'v5p_train_150_d1_tw2_0'
    out = root/'fit_180s_probe'
    result = run_case(iid,2,20261114,180.,'fit',('dr_alns',),checkpoint,out,collect=True)[0]
    rollout = torch.load(out/'session_rollout.pt',map_location='cpu',weights_only=False)
    assert result['online_seconds']>=180.
    assert all(r['step_rate']==0. and r['action']['q']==q_values(r['n'])[r['action']['qi']]
               for r in rollout['rows'])
    normal = [b for b in result['batches'] if not b.get('supplemental', False)]
    assert [b['m'] for b in normal]==[2+i%4 for i in range(len(normal))]
    batches = {b['index']: b for b in result['batches']}
    assert set(rollout['coverage'])=={f'{m}:{stage}' for m in GOALS for stage in range(3)}
    rows = []
    for m in GOALS:
        for stage in range(3):
            group = [r for r in rollout['rows'] if (r['m'],r['stage'])==(m,stage)]
            assert group
            for r in group:
                batch = batches[r['batch']]
                if batch.get('stage') is None:
                    assert 60*stage<=r['elapsed_seconds']<60*(stage+1)
                elif batch['supplemental']:
                    assert r['supplemental'] and batch['start_seconds']>=180. and batch['stage']==stage
                else:
                    assert batch['stage']==stage==min(2,int(batch['start_seconds']/60.))
            rows.extend(group[:8])
    error = 0.
    with torch.no_grad():
        for indices in group_indices(rows):
            group = [rows[i] for i in indices]
            macro,micro,_ = model.evaluate_actions(group)
            stored = np.asarray([r['old_macro']+r['old_micro'] for r in group])
            error = max(error, float(np.max(np.abs((macro+micro).cpu().numpy()-stored))))
    assert error<1e-6
    receipt = actor_step(model,torch.optim.Adam(model.parameters(),lr=.002),rows,
                         torch.linspace(-1,1,len(rows),device=model.device))
    assert np.isfinite(receipt['grad_norm']) and receipt['grad_norm']>0.
    return dict(iid=iid,seconds=result['online_seconds'],coverage=rollout['coverage'],
                likelihood_max_error=error,grad_norm=receipt['grad_norm'])


def legacy_smoke(m, iid):
    source = WORK1/f'smoke/M{m}/{iid}'
    meta = read(source/'CASE.json')
    assert meta['seconds']==5. and meta['seed']==TEST_SEEDS[0]
    assert read(source/'COMPLETE.json')['passed']
    reports = [read(source/f'results/{method}.json') for method in REUSED_METHODS]
    assert all(r['budget_seconds']==5. and r['active_objectives']==list(GOALS[m]) and
               r['physical_audit_passed'] for r in reports)
    return reports


def main():
    psutil.Process().cpu_affinity([6,7])
    root = ROOT/'smoke'
    root.mkdir(exist_ok=True)
    receipt = {}
    try:
        budgets = validate_source()
        receipt['reused_formal_results'] = audit_source()
        torch.set_num_threads(1)
        torch.manual_seed(20261114)
        model = DRALNSController().cuda().eval()
        checkpoint = root/'initial_dr_alns.pt'
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint,map_location=model.device,weights_only=True))
        else:
            torch.save(model.state_dict(),checkpoint)
        receipt['permutation_max_error'] = check_policy(model)
        receipt['probe'] = probe(model,checkpoint,root)
        summary = {}
        reused_smoke_searches = 0
        for m in (2,5):
            results = []
            for n in SCALES:
                iid = f'{n}-0-0'
                old = legacy_smoke(m,iid)
                formal = read_results(m,iid,TEST_SEEDS[0],budgets[iid])
                case = root/f'M{m}/{iid}'
                reused_smoke_searches += sum((case/f'results/{method}.json').is_file() for method in NEW_TEST_METHODS)
                new = run_case(iid,m,TEST_SEEDS[0],5.,'test',NEW_TEST_METHODS,checkpoint,case)
                check_common_initial(old+formal+new)
                assert all(r['batches'] and sum(x['attempts'] for x in r['per_direction'])>0 for r in new)
                results.extend(report_input(r) for r in old+new)
            out = root/f'analysis/by_m/M{m}'
            summary[m] = report_dimension(results,out,m)
            for file,count in (('paired_tests_vs_ours.csv',20),('all_pairs_tests.csv',60)):
                with (out/file).open(encoding='utf-8-sig',newline='') as handle:
                    assert len(list(csv.DictReader(handle)))==count
        cross_summary(root/'analysis',summary,'5 秒技术冒烟')
        dump(ROOT/'SMOKE.json',dict(passed=True,verified_searches=18,new_searches=18-reused_smoke_searches,
                                    reused_smoke_searches=reused_smoke_searches,**receipt))
    except Exception:
        dump(ROOT/'SMOKE.json',dict(passed=False,error=traceback.format_exc(),**receipt))
        raise


if __name__=='__main__':
    main()
