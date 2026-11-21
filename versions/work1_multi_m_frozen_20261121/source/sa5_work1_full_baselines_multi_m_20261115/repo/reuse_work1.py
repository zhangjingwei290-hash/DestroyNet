"""Read audited Work1 results without writing into the completed experiment."""
from hashlib import sha256

from settings import GOALS, REUSED_METHODS, SOURCE, TEST_IDS, TEST_SEEDS, WORK1, WORK1_SHA256, read


def validate_source():
    selected = read(WORK1/'SELECTED_CHECKPOINT.json')
    checkpoint = WORK1/'checkpoints/cycle_8.pt'
    assert selected['selected']['checkpoint'] == checkpoint.stem
    assert selected['sha256'] == sha256(checkpoint.read_bytes()).hexdigest() == WORK1_SHA256
    complete = read(WORK1/'COMPLETE.json')
    assert complete['passed'] and complete['runs'] == 324
    assert complete['checkpoint_sha256'] == WORK1_SHA256
    for m in GOALS:
        audit = read(WORK1/f'analysis/by_m/M{m}/AUDIT.json')
        assert audit['passed'] and audit['runs'] == 81
    return read(SOURCE/'eval_config.json')['solve_seconds_by_instance']


def read_results(m, iid, seed, seconds):
    case = WORK1/f'test/M{m}/{iid}/{seed}'
    expected = dict(iid=iid, m=m, seed=seed, seconds=seconds, split='test',
                    methods=list(REUSED_METHODS), mixed_objectives=False,
                    checkpoint_sha256=WORK1_SHA256)
    assert read(case/'CASE.json') == expected, case
    complete = read(case/'COMPLETE.json')
    assert complete['passed'] and complete['physical_audit'] and complete['searches'] == 3, case
    reports = []
    for name in REUSED_METHODS:
        result = read(case/f'results/{name}.json')
        assert result['method'] == name and result['physical_audit_passed'] and result['archive'], case
        expected = dict(iid=iid, seed=seed, split='test', budget_seconds=seconds,
                        active_objectives=list(GOALS[m]))
        assert all(result[key] == value for key, value in expected.items()), case
        reports.append(result)
    check_common_initial(reports)
    return reports


def check_common_initial(reports):
    first = reports[0]
    for result in reports:
        assert result['initial_population'] == first['initial_population'], (
            result['iid'], result['seed'], result['method'], 'initial_population')
        assert result['reference_directions'] == first['reference_directions']


def audit_source():
    budgets = validate_source()
    count = 0
    for m in GOALS:
        for iid in TEST_IDS:
            for seed in TEST_SEEDS:
                count += len(read_results(m, iid, seed, budgets[iid]))
    return count


def report_input(result):
    """Retain the fields needed for reporting while the full report stays on disk."""
    fields = ('method','iid','seed','budget_seconds','physical_audit_passed',
              'active_objectives','scales','reference_directions','initial_population')
    summary = {key: result[key] for key in fields}
    summary['archive'] = [dict(objectives=point['objectives']) for point in result['archive']]
    summary['batch_count'] = len(result['batches'])
    summary['attempt_count'] = sum(row['attempts'] for row in result['per_direction'])
    sums = [0]*7
    counts = [0]*7
    if result['method'] != 'vnd':
        for record in result['records']:
            if not record['late'] and 1 <= record['step'] <= 7:
                step = record['step']-1
                sums[step] += record['q']
                counts[step] += 1
    summary['step_totals'] = list(zip(sums, counts))
    return summary
