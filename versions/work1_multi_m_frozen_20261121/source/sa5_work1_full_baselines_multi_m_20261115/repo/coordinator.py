"""Train once, audit convergence, validate checkpoints and evaluate one locked model."""
from hashlib import sha256
import argparse
import os
import math
import sys
import traceback

from settings import THREAD_ENV
os.environ.update(THREAD_ENV)

import numpy as np
import torch
from scipy.stats import rankdata
import psutil

from settings import (ALL_METHODS, F, GOALS, MAX_CYCLES, NEW_TEST_METHODS, ROOT, SOURCE, TEST_IDS,
                      TEST_SEEDS, TRAIN_SEED, TRAIN_SECONDS, VALIDATION_SECONDS, WORK1_SHA256, dump, read)
sys.path.extend((str(SOURCE/'stage2_repo'), str(SOURCE)))

from convergence import assess, panel_outputs
from gate_ppo import Critic, update
from dr_alns import DRALNSController
from reuse_work1 import check_common_initial, read_results, report_input, validate_source
from reports import common_reference, cross_summary, metrics, points, report_dimension, table
from runner import run_case
from training_pool import ReplayPool, schedule, validation_panel


def train():
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    actor = DRALNSController().cuda()
    critic = Critic(expert_priors=False).cuda()
    actor_opt = torch.optim.Adam(actor.parameters(),lr=.002)
    critic_opt = torch.optim.Adam(critic.parameters(),lr=.003)
    pool = ReplayPool()
    history = []
    previous = None
    first_stable_cycle = None
    actual_sampling_seconds = 0.
    checkpoints = ROOT/'checkpoints_dr_alns'
    checkpoints.mkdir(exist_ok=True)
    fit_ids = set(read(F/'data/FIT_MANIFEST.json')['fit_ids'])
    for cycle in range(1, MAX_CYCLES+1):
        current = checkpoints/f'behavior_{cycle:02d}.pt'
        if current.exists():
            saved = torch.load(current, map_location=actor.device, weights_only=True)
            torch.testing.assert_close(actor.state_dict(), saved)
            actor.load_state_dict(saved)
        else:
            torch.save(actor.state_dict(), current)
        cases = []
        for iid,cell in schedule(cycle):
            assert iid in fit_ids
            out = ROOT/f'training/cycle_{cycle:02d}/{iid}'
            dump(ROOT/'progress.json',dict(phase='fit',cycle=cycle,iid=iid))
            result = run_case(iid,2,TRAIN_SEED+cycle,TRAIN_SECONDS,'fit',('dr_alns',),current,out,collect=True)[0]
            actual_sampling_seconds += result['online_seconds']
            del result
            sampled=torch.load(out/'session_rollout.pt',weights_only=False,map_location='cpu')
            cases.append((iid,cell,sampled['rows']))
        pool.add(cases,rng)
        del cases,sampled
        fraction = (1+math.cos(math.pi*(cycle-1)/(MAX_CYCLES-1)))/2
        actor_opt.param_groups[0]['lr'] = .0002 + (.002-.0002)*fraction
        dump(ROOT/'progress.json',dict(phase='ppo_update',cycle=cycle))
        statistics=update(actor,critic,actor_opt,critic_opt,pool,rng)
        panel=pool.reference_rows()
        if cycle==1:
            torch.save(panel,ROOT/'ref_panel.pt')
        prediction=panel_outputs(actor,panel,dr=True)
        receipt=assess(cycle,panel,prediction,previous,statistics['critic_ev'],history)
        receipt.update(ppo=statistics,unique_fit_instances_seen=len(pool.seen),
                       effective_sampling_seconds=cycle*3*TRAIN_SECONDS,actual_sampling_seconds=actual_sampling_seconds,
                       replay_cycles=len(pool.cycles))
        history.append(receipt)
        previous=prediction
        if cycle in (4,6,8,10,12):
            torch.save(actor.state_dict(),checkpoints/f'cycle_{cycle}.pt')
        dump(ROOT/'dr_alns_training_history.json',history)
        if receipt['stability_threshold_met'] and first_stable_cycle is None:
            first_stable_cycle = cycle
            torch.save(actor.state_dict(),checkpoints/'converged.pt')
    dump(ROOT/'DR_ALNS_TRAINING_COMPLETE.json',dict(**history[-1],stop_reason='fixed_cycle_budget_completed',
                                                   first_stable_cycle=first_stable_cycle,
                                                   checkpoint=str(checkpoints/f'cycle_{MAX_CYCLES}.pt')))



def validate():
    training = read(ROOT/'DR_ALNS_TRAINING_COMPLETE.json')
    paths = sorted((ROOT/'checkpoints_dr_alns').glob('cycle_*.pt'),
                   key=lambda p: int(p.stem.split('_')[1]))
    if training['first_stable_cycle'] is not None:
        paths.append(ROOT/'checkpoints_dr_alns/converged.pt')
    scores = []
    panel = validation_panel()
    for m in GOALS:
        summaries = {p.stem: [] for p in paths}
        for iid in panel:
            results = {}
            for path in paths:
                dump(ROOT/'progress.json', dict(phase='validation', iid=iid, m=m, checkpoint=path.stem))
                out = ROOT/f'validation/{path.stem}/M{m}/{iid}'
                results[path.stem] = run_case(iid,m,TRAIN_SEED,VALIDATION_SECONDS,'validation',('dr_alns',),path,out)[0]
            scale = np.asarray(next(iter(results.values()))['scales'])[list(GOALS[m])]
            ref = common_reference([points(r) for r in results.values()], scale)
            for name, result in results.items():
                summaries[name].append(metrics(points(result), ref))
        for name, runs in summaries.items():
            scores.append(dict(m=m,checkpoint=name,hv=float(np.mean([r['hv'] for r in runs])),
                               igd_plus=float(np.mean([r['igd_plus'] for r in runs]))))
        rows = [r for r in scores if r['m']==m]
        for r, hv, igd in zip(rows,rankdata([-r['hv'] for r in rows]),rankdata([r['igd_plus'] for r in rows])):
            r.update(hv_rank=float(hv), igd_plus_rank=float(igd))
        table(ROOT/'analysis/ABSORPTION_CURVE.csv', scores)
    ranks = []
    for path in paths:
        rows = [r for r in scores if r['checkpoint']==path.stem]
        ranks.append(dict(checkpoint=path.stem,
                          rank_sum=float(np.mean([r['hv_rank']+r['igd_plus_rank'] for r in rows])),
                          mean_hv=float(np.mean([r['hv'] for r in rows]))))
    best = min(ranks,key=lambda r:(r['rank_sum'],-r['mean_hv'],r['checkpoint']!='converged'))
    selected = ROOT/'checkpoints_dr_alns'/f"{best['checkpoint']}.pt"
    dump(ROOT/'SELECTED_DR_ALNS_CHECKPOINT.json',dict(path=str(selected),sha256=sha256(selected.read_bytes()).hexdigest(),
                                              validation_ids=panel,selected=best,ranks=ranks,
                                              training_stability_threshold_met=training['stability_threshold_met'],
                                              training_cycle=training['cycle'],unique_fit_seen=training['unique_fit_instances_seen']))
    convergence_report(best)


def convergence_report(selected=None):
    history = read(ROOT/'dr_alns_training_history.json')
    lines = ['# fit180 收敛与官方验证选权','',
             '|周期|FIT 实例|面板状态|粒度漂移|模式漂移|Critic EV|收敛|',
             '|---:|---:|---:|---:|---:|---:|---|']
    for r in history:
        vals = [r[k] for k in ('cycle','unique_fit_instances_seen','panel_states','delta_u',
                               'delta_mode','critic_ev','stability_threshold_met')]
        lines.append('|'+'|'.join(f'{x:.6g}' if isinstance(x,float) else str(x) for x in vals)+'|')
    lines += ['', '最终停止原因 ' + read(ROOT/'DR_ALNS_TRAINING_COMPLETE.json')['stop_reason']]
    if selected is not None:
        lines += ['', f"官方验证集选中 {selected['checkpoint']}，跨维度平均秩和 {selected['rank_sum']:.4f}。"]
    (ROOT/'DR_ALNS_VALIDATION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def test():
    selected = read(ROOT/'SELECTED_DR_ALNS_CHECKPOINT.json')
    from pathlib import Path
    checkpoint = Path(selected['path'])
    assert sha256(checkpoint.read_bytes()).hexdigest() == selected['sha256']
    budgets = validate_source()
    summary = {}
    per_m_new = len(TEST_IDS)*len(TEST_SEEDS)*len(NEW_TEST_METHODS)
    for m in (5,2,3,4):
        results = []
        for seed in TEST_SEEDS:
            for iid in TEST_IDS:
                dump(ROOT/'progress.json',dict(phase='test',iid=iid,m=m,seed=seed,
                                                finished_m=list(summary),completed_in_m=len(results),
                                                new_completed_total=len(summary)*per_m_new+len(results)//2))
                reused = read_results(m,iid,seed,budgets[iid])
                new = run_case(iid,m,seed,budgets[iid],'test',NEW_TEST_METHODS,checkpoint,
                               ROOT/f'test/M{m}/{iid}/{seed}')
                check_common_initial(reused+new)
                results.extend(report_input(result) for result in reused+new)
        summary[m] = report_dimension(results,ROOT/f'analysis/by_m/M{m}',m)
        cross_summary(ROOT/'analysis',summary,'正式测试')
        dump(ROOT/'progress.json',dict(phase='test_dimension_complete',m=m,finished_m=list(summary),
                                       completed_in_m=len(results)))
    total = len(summary)*len(TEST_IDS)*len(TEST_SEEDS)*len(ALL_METHODS)
    dump(ROOT/'COMPLETE.json',dict(passed=True,runs=total,reused=total//2,new=total//2,dimensions=list(summary),
                                   checkpoint_sha256=selected['sha256'],
                                   reused_checkpoint_sha256=WORK1_SHA256))
    dump(ROOT/'progress.json',dict(phase='complete',finished_m=list(summary),completed=total))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--formal-confirmed', action='store_true')
    args = parser.parse_args()
    if not args.formal_confirmed:
        parser.error('Formal training and testing require the separate second-stage authorization.')
    psutil.Process().cpu_affinity([6,7])
    try:
        if not (ROOT/'SMOKE.json').exists():
            from smoke import main as smoke
            smoke()
        audit = read(ROOT/'SMOKE.json')
        if not (audit['passed'] and audit['verified_searches']==18 and audit['reused_formal_results']==324):
            raise RuntimeError('Baseline smoke has not passed')
        if not (ROOT/'DR_ALNS_TRAINING_COMPLETE.json').exists():
            train()
        if not (ROOT/'SELECTED_DR_ALNS_CHECKPOINT.json').exists():
            convergence_report()
            validate()
        test()
    except Exception:
        dump(ROOT/'FAILURE.json',dict(error=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
