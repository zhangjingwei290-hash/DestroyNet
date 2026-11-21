"""Technical acceptance of the model, persistent search, and three-method runner."""
import csv
import os
import sys
import traceback
from hashlib import sha256
from itertools import product

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

from settings import F, GOALS, METHODS, ROOT, SCALES, SOURCE, TEST_SEEDS, WORKERS, dump, read
sys.path.extend((str(SOURCE/'stage2_repo'), str(SOURCE)))

import numpy as np
import torch

from convergence import assess, panel_outputs
from dra import reference_directions
from gate_ppo import actor_step, Critic, update
from network import ObjectiveSetController, group_indices
from objective_space import dynamic_coordinates, dynamic_score, union
from reports import cross_summary, report_dimension
from runner import run_case
from training_pool import ReplayPool, schedule, validation_panel
from vnd_unit import four_neighborhood_unit


def data_and_schedule():
    manifest = read(F/'data/FIT_MANIFEST.json')
    hashes = {x['path']: x['sha256'] for x in read(F/'PACKAGE_CONTENTS.json')['files']}
    fingerprints = {}
    fit = set(manifest['fit_ids'])
    for split, ids in (('fit',fit),('validation',set(manifest['excluded_validation_ids']))):
        paths = list((F/'data'/split).glob('*.json'))
        assert {p.stem for p in paths} == ids
        fingerprints[split] = set()
        for path in paths:
            assert sha256(path.read_bytes()).hexdigest() == hashes[path.relative_to(F).as_posix()]
            row = read(path)
            assert row['instance_id'] == path.stem
            matrix = np.asarray(row['distance_matrix'])
            duration = np.asarray(row['duration_matrix'])
            assert np.any(matrix != matrix.T) and np.any(duration != duration.T)
            fingerprints[split].add(row['instance_fingerprint'])
        assert len(fingerprints[split]) == len(ids)
    assert fingerprints['fit'].isdisjoint(fingerprints['validation'])
    coverage = {n:set() for n in SCALES}
    for cycle in range(1,13):
        cases = list(schedule(cycle))
        assert len(cases) == 3 and {c[0] for _,c in cases} == set(SCALES)
        for iid, cell in cases:
            assert iid in fit and cell not in coverage[cell[0]]
            coverage[cell[0]].add(cell)
    return dict(fit_sha256=180,validation_sha256=45,asymmetric_instances=225,
                distinct_cells_at_cycle_12=sum(map(len,coverage.values())),
                validation_panel=validation_panel())


def projection_check():
    active=GOALS[2]
    a=np.array([5.,10.,20.,30.,40.])
    b=np.array([500.,10.,20.,2000.,3000.])
    scale=np.ones(5)*10
    weights=np.array([0.,.5,.5,0.,0.])
    ideal,span=dynamic_coordinates([a,b],scale,scale*20,active)
    def score(x):
        return dynamic_score(x,weights,ideal,span,scale,scale,1.,.001,active)
    assert score(a)==score(b)
    assert len(union([], [dict(objectives=x.tolist()) for x in (a,b)],active))==1
    counts={m:len(reference_directions(active)) for m,active in GOALS.items()}
    assert counts=={2:100,3:91,4:120,5:126}
    return counts


def objectives_check(model):
    errors={}
    for m in range(2,7):
        tokens=torch.randn(2,m,6,device=model.device)
        search=torch.randn(2,17,device=model.device)
        objective_ids=torch.randperm(6,device=model.device)[:m].expand(2,-1)
        permutation=torch.randperm(m,device=model.device)
        a, r=model(tokens,objective_ids,search)
        b, s=model(tokens[:,permutation],objective_ids[:,permutation],search)
        torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)
        torch.testing.assert_close(r,s,rtol=1e-5,atol=2e-6)
        assert (a>0).all() and torch.allclose(a.sum(-1),torch.ones(2,device=model.device))
        errors[m]=max(float((a-b).abs().max().detach()),float((r-s).abs().max().detach()))
    return errors


def fit_checks(model, checkpoint, root):
    # A single requested-horizon integration probe with a fixed initial controller.
    # Its transitions and diagnostic update stay under smoke/.
    iid='v5p_train_150_d1_tw2_0'
    out=root/'fit_180s_probe'
    result=run_case(iid,2,20261114,180.,'fit',METHODS[:1],checkpoint,out,collect=True)[0]
    receipt=torch.load(out/'session_rollout.pt',weights_only=False,map_location='cpu')
    rows=receipt['rows']
    assert result['online_seconds']>=180.
    assert [b['m'] for b in result['batches']]==[2+i%4 for i in range(len(result['batches']))]
    assert [s['population_size'] for s in result['mixed_objective_states']]==[100,91,120,126]
    states=result['mixed_objective_states']
    assert all(s['archive_size']>1 for s in states), states
    for state in states:
        interval=max(5,state['population_size']//WORKERS)
        assert state['utility_updates']==state['generations']//interval>0, state
    assert len(receipt['coverage'])==12
    chosen=[]
    for m in GOALS:
        for stage in range(3):
            group=[r for r in rows if (r['m'],r['stage'])==(m,stage)]
            assert group
            assert all(60*stage<=r['elapsed_seconds']<60*(stage+1) for r in group)
            chosen.extend(group[:8])
    with torch.no_grad():
        for ids in group_indices(chosen):
            group=[chosen[i] for i in ids]
            macro,micro,_=model.evaluate_actions(group)
            np.testing.assert_allclose(macro.cpu().numpy(),[r['old_macro'] for r in group],atol=1e-6,rtol=0)
            np.testing.assert_allclose(micro.cpu().numpy(),[r['old_micro'] for r in group],atol=1e-6,rtol=0)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    step=actor_step(model,opt,chosen,torch.linspace(-1,1,len(chosen),device=model.device))
    grads={name:float(p.grad.norm()) if p.grad is not None else 0. for name,p in model.named_parameters()}
    assert all(np.isfinite(x) and x>0 for x in grads.values()), grads
    assert grads['obj_set_encoder.seed']>1e-5, grads
    assert model.body[-1].weight.grad[:16].norm()>0
    assert model.body[-1].weight.grad[16:19].norm()>0
    assert model.body[-1].weight.grad[19:].norm()>0

    test_pool=ReplayPool()
    rng=np.random.default_rng(20261114)
    for cycle in range(5):
        # Tag copies with distinct cells to test the balancing and FIFO contract.
        test_pool.add([(f'probe_{cycle}',(150,cycle//5,cycle%5),rows)],rng)
    assert len(test_pool.cycles)==4
    assert {(cell[2]) for stratum in test_pool.cycles for cell,_,_ in stratum}=={1,2,3,4}
    batch=test_pool.balanced(rng)
    assert len(batch)==144 and {r['m'] for r in batch}==set(GOALS)
    critic=Critic().cuda()
    diagnostic=update(model,critic,opt,torch.optim.Adam(critic.parameters(),lr=.003),test_pool,rng)
    assert np.isfinite(diagnostic['critic_ev'])
    assert all(e['approx_kl']<=.015 for e in diagnostic['actor_epochs'] if e['accepted'])
    predictions=panel_outputs(model,chosen)
    prior=dict(predictions,u=predictions['u']+.005)
    assert assess(8,chosen,predictions,prior,.51,[dict(drift_pass=True)])['stability_threshold_met']
    assert not assess(8,chosen,predictions,prior,.49,[dict(drift_pass=True)])['stability_threshold_met']
    return dict(iid=iid,online_seconds=result['online_seconds'],coverage=receipt['coverage'],
                states=result['mixed_objective_states'],rollout_rows=len(rows),
                matched_likelihoods=len(chosen),gradients=grads,ppo=step,
                diagnostic_update=diagnostic)


def main():
    root=ROOT/'smoke'
    root.mkdir(exist_ok=True)
    checks={}
    try:
        checks['data']=data_and_schedule()
        checks['direction_counts']=projection_check()
        torch.set_num_threads(1)
        torch.manual_seed(20261114)
        model=ObjectiveSetController().cuda().eval()
        checkpoint=root/'initial.pt'
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location=model.device,weights_only=True)
            for name,value in model.state_dict().items():
                torch.testing.assert_close(value,saved[name],rtol=0.,atol=0.)
        else:
            torch.save(model.state_dict(),checkpoint)
        checks['objective_set_permutation_max_error']=objectives_check(model)
        os.environ['CASE_ROOT']=str(root/'unit')
        checks['vnd_unit']=four_neighborhood_unit()
        checks['mixed_180s_and_ppo']=fit_checks(model,checkpoint,root/'training_units')
        dump(root/'UNIT_CHECKS.json',checks)
        summary={}
        checks['runs']=[]
        for m in (2,5):
            results=[]
            for n in SCALES:
                iid=f'{n}-0-0'
                case=run_case(iid,m,TEST_SEEDS[0],5.,'test',METHODS,checkpoint,root/f'M{m}/{iid}')
                for r in case:
                    assert len(r['initial_population'])==checks['direction_counts'][m]
                    assert r['batches'] and all(len(b['order'])==len(set(b['order']))==16 for b in r['batches'])
                    assert sum(s['attempts'] for s in r['per_direction'])>0
                    checks['runs'].append(dict(m=m,iid=iid,method=r['method'],batches=len(r['batches']),
                                               attempts=sum(s['attempts'] for s in r['per_direction'])))
                results.extend(case)
                dump(root/'progress.json',dict(completed=len(checks['runs']),expected=18,m=m,iid=iid))
            out=root/f'analysis/by_m/M{m}'
            summary[m]=report_dimension(results,out,m)
            with (out/'per_instance.csv').open(encoding='utf-8-sig',newline='') as handle:
                rows=list(csv.DictReader(handle))
            assert len(rows)==9 and all(row['merged_hv']==row['mean_run_hv'] and
                                       row['merged_igd_plus']==row['mean_run_igd_plus'] and
                                       row['sd_run_hv']==row['sd_run_igd_plus']=='' for row in rows), rows
            with (out/'paired_tests.csv').open(encoding='utf-8-sig',newline='') as handle:
                tests=list(csv.DictReader(handle))
            for aggregation in ('merged','mean_run'):
                family=[row for row in tests if row['aggregation']==aggregation]
                assert len(family)==6 and all(float(row['raw_p'])<=float(row['holm_p'])<=1. for row in family)
        cross_summary(root/'analysis',summary,'5 秒技术冒烟')
        dump(ROOT/'SMOKE.json',dict(passed=True,formal_started=False,technical_searches=18,**checks))
    except BaseException:
        dump(ROOT/'SMOKE.json',dict(passed=False,formal_started=False,error=traceback.format_exc(),**checks))
        raise


if __name__=='__main__':
    main()
