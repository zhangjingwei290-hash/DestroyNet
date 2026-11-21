"""Verify the Work1 archive and reproduce its six-method statistics offline."""
import ast
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / 'versions/work1_multi_m_frozen_20261121'
FROZEN = ROOT / 'versions/v5_step5_r2_frozen_20261102'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def compare_tables(left, right):
    with left.open(encoding='utf-8-sig', newline='') as stream:
        expected = list(csv.DictReader(stream))
    with right.open(encoding='utf-8-sig', newline='') as stream:
        actual = list(csv.DictReader(stream))
    assert len(expected) == len(actual), left
    for expected_row, actual_row in zip(expected, actual):
        assert expected_row.keys() == actual_row.keys(), left
        for key, value in expected_row.items():
            other = actual_row[key]
            if value == other:
                continue
            assert math.isclose(float(value), float(other), rel_tol=1e-9, abs_tol=1e-12), (left, key, value, other)


def main():
    manifest = read(VERSION / 'PACKAGE_CONTENTS.json')['files']
    actual_files = {path.relative_to(VERSION).as_posix() for path in VERSION.rglob('*')
                    if path.is_file() and path.name not in ('PACKAGE_CONTENTS.json', 'VERIFICATION.json')}
    assert {item['path'] for item in manifest} == actual_files
    for item in manifest:
        path = VERSION / item['path']
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], path
        assert item['bytes'] < 100 * 1024 * 1024, path
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    declaration = read(VERSION / 'FREEZE_DECLARATION.json')
    assert sha(VERSION / declaration['deployed']) == declaration['deployed_sha256']
    for expert in declaration['experts']:
        assert sha(ROOT / expert['path']) == expert['sha256']
    selected = read(VERSION / 'evidence/work1/SELECTED_CHECKPOINT.json')
    assert selected['selected']['checkpoint'] == 'cycle_8'
    assert selected['sha256'] == declaration['deployed_sha256']
    baseline_selected = read(VERSION / 'evidence/baselines/SELECTED_DR_ALNS_CHECKPOINT.json')
    assert sha(VERSION / 'checkpoints/baselines/cycle_12.pt') == baseline_selected['sha256']
    training = read(VERSION / 'evidence/work1/TRAINING_COMPLETE.json')
    assert training['cycle'] == 12 and not training['stability_threshold_met']
    assert training['stop_reason'] == 'max_cycles_without_convergence'
    history = read(VERSION / 'evidence/work1/training_history.json')
    assert len(history) == 12 and history[-1]['unique_fit_instances_seen'] == 36

    source = VERSION / 'source/sa5_work1_soft_expert_multi_m_20261114/repo/evaluate_case.py'
    parsed = ast.parse(source.read_text(encoding='utf-8-sig'))
    physical_function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == 'physical')
    namespace = {}
    exec(compile(ast.Module(body=[physical_function], type_ignores=[]), str(source), 'exec'), namespace)
    physical = namespace['physical']
    baseline_repo = VERSION / 'source/sa5_work1_full_baselines_multi_m_20261115/repo'
    sys.path.insert(0, str(baseline_repo))
    from reports import report_dimension

    inputs = read(VERSION / 'data/INPUT_ROLES.json')
    seen = set()
    physical_solutions = 0
    verified_tables = 0
    with TemporaryDirectory(prefix='work1_archive_verify_') as temporary:
        for m in (2, 3, 4, 5):
            results = []
            for label in ('work1', 'baselines'):
                path = VERSION / f'results/{label}/test/M{m}.jsonl.gz'
                with gzip.open(path, 'rt', encoding='utf-8') as stream:
                    results.extend(json.loads(line)['result'] for line in stream)
            assert len(results) == 162
            instances = {iid: read(FROZEN / f'data/test/{iid}.json') for iid in inputs['test_ids']}
            initial_audited = set()
            for result in results:
                key = (m, result['iid'], result['seed'], result['method'])
                assert key not in seen and result['physical_audit_passed']
                seen.add(key)
                assert result['seed'] in inputs['seeds'] and result['iid'] in inputs['test_ids']
                assert result['active_objectives'] == declaration['goals'][str(m)]
                assert result['directions'] == declaration['reference_directions'][str(m)]
                assert len(result['initial_population']) == result['directions']
                assert result['budget_seconds'] == inputs['budgets'][result['iid']]
                for direction in result['reference_directions']:
                    assert all(value >= 0 for value in direction)
                    assert math.isclose(sum(direction), 1., abs_tol=1e-12)
                solutions = result['archive']
                initial_key = result['iid'], result['seed']
                if initial_key not in initial_audited:
                    solutions = solutions + result['initial_population']
                    initial_audited.add(initial_key)
                for solution in solutions:
                    physical(instances[result['iid']], solution)
                    physical_solutions += 1
            destination = Path(temporary) / f'M{m}'
            destination.mkdir()
            report_dimension(results, destination, m)
            expected = VERSION / f'analysis/baselines/by_m/M{m}'
            for filename in ('per_run.csv', 'per_instance.csv', 'macro.csv', 'behavior.csv',
                             'all_pairs_tests.csv', 'paired_tests_vs_ours.csv'):
                compare_tables(expected / filename, destination / filename)
                verified_tables += 1
            print(f'M={m}: 162 paired results, physical audit and six statistical tables verified', flush=True)
    assert len(seen) == 648
    receipt = dict(passed=True, version=VERSION.name, files=len(manifest),
                   unique_formal_runs=len(seen), physical_solutions=physical_solutions,
                   reproduced_tables=verified_tables, deployed_sha256=declaration['deployed_sha256'],
                   formal_dimensions=[2, 3, 4, 5], shared_initial_population=True,
                   training_executed=False, solver_search_executed=False)
    (VERSION / 'VERIFICATION.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
