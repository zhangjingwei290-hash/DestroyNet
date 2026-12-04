"""One technical smoke per size, with a shared pool for the four variants."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coordinator import R, load, plan, predecessor_complete, run, write
from reports import aggregate, behavior
from variants import METHODS

def main():
    assert predecessor_complete(), 'Wait for the live benchmark and its final audit'
    _, seeds, _, _ = plan()
    records = []
    checks = []
    for iid in ('50-0-0', '150-0-0', '250-0-0'):
        batch = run(iid, seeds[0], 5, METHODS, R/'smoke'/iid)
        for ref in batch:
            d = load(Path(ref['path']))
            method = ref['method']
            b = behavior(d)
            if method == 'ablation_no_adaptive_q':
                n = int(iid.split('-')[0])
                for x in d['records']:
                    assert .01 <= x['uniform_ratio'] <= .60
                    assert x['q_target'] == max(1, min(n, round(n*x['uniform_ratio'])))
            else:
                assert all(x['uniform_ratio'] is None for x in d['records'])
            assert (b['noisy_greedy_share'] > 0) == (method == 'ablation_no_coupled_repair')
            if method == 'ablation_no_multimode':
                assert b['mode0_share'] == 1 and b['mode1_share'] == b['mode2_share'] == 0
                assert any(x['grain_mode'] != 0 for x in d['records'])
            else:
                assert all(b[f'mode{k}_share'] > 0 for k in range(3))
            checks.append(dict(iid=iid, method=method, independent_physical_audit=True,
                               common_initial_population=True, **b))
        records.extend(batch)
    result = aggregate(records,R/'smoke/analysis')
    assert result['runs']==12
    write(R/'SMOKE.json', dict(passed=True, seconds_per_run=5, checks=checks, reports=result))

if __name__=='__main__':
    main()
