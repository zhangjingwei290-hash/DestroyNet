"""Archive completed Work1 sources, checkpoints and compact experimental records."""
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

PUBLICATION = Path(__file__).resolve().parents[1]
EXPERIMENTS = PUBLICATION.parent / 'fuxian/DPR/runs/experiments'
VERSION = PUBLICATION / 'versions/work1_multi_m_frozen_20261121'
FROZEN = PUBLICATION / 'versions/v5_step5_r2_frozen_20261102'
EXPERIMENT_NAMES = {
    'work1': 'sa5_work1_soft_expert_multi_m_20261114',
    'baselines': 'sa5_work1_full_baselines_multi_m_20261115',
}
COPIED = []
TRANSFORMED = []
RAW_TRAINING = []


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(relative, value):
    target = VERSION / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def copy(source, relative):
    target = VERSION / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    source_sha = sha(source)
    assert source_sha == sha(target), source
    COPIED.append(dict(path=relative, source=str(source), bytes=source.stat().st_size, sha256=source_sha))


def compact(result):
    retained = {key: value for key, value in result.items() if key not in ('records', 'vnd_sessions')}
    rows = result['records']
    retained['batch_count'] = len(result['batches'])
    retained['attempt_count'] = sum(row['attempts'] for row in result['per_direction'])
    retained['step_totals'] = [
        [sum(row['q'] for row in rows if not row['late'] and row['step'] == step),
         sum(not row['late'] and row['step'] == step for row in rows)]
        for step in range(1, 8)
    ]
    retained['recorded_behavior'] = dict(
        mode_counts=dict(Counter(str(row['mode']) for row in rows if 'mode' in row)),
        repair_counts=dict(Counter(row['repair'] for row in rows)),
        late=sum(bool(row['late']) for row in rows),
        accepted=sum(bool(row['accepted']) for row in rows),
    )
    return retained


def pack_results(root, label, phase):
    files = sorted((root / phase).glob('**/results/*.json'))
    paths = defaultdict(list)
    for source in files:
        parts = source.relative_to(root / phase).parts
        group = next((part for part in parts if part in ('M2', 'M3', 'M4', 'M5')), 'mixed')
        paths[group].append(source)
    count = 0
    event_path = VERSION / f'training/{label}_step_records.jsonl.gz'
    event_path.parent.mkdir(parents=True, exist_ok=True)
    events = gzip.open(event_path, 'wt', encoding='utf-8') if phase == 'training' else None
    try:
        for group, sources in paths.items():
            relative = f'results/{label}/{phase}/{group}.jsonl.gz'
            target = VERSION / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(target, 'wt', encoding='utf-8', compresslevel=6) as output:
                for source in sources:
                    data = source.read_bytes()
                    result = json.loads(data)
                    assert result['physical_audit_passed'] and result['archive'], source
                    digest = hashlib.sha256(data).hexdigest()
                    source_path = source.relative_to(root).as_posix()
                    packed = dict(source=source_path, source_sha256=digest, result=compact(result),
                                  omitted_event_counts={key: len(result.get(key, []))
                                                        for key in ('records', 'vnd_sessions')})
                    output.write(json.dumps(packed, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
                    TRANSFORMED.append(dict(path=relative, source=str(source), source_sha256=digest,
                                            iid=result['iid'], seed=result['seed'], method=result['method'],
                                            objectives=result['active_objectives']))
                    if events is not None:
                        events.write(json.dumps(dict(source=source_path, records=result['records']),
                                                ensure_ascii=False, separators=(',', ':')) + '\n')
                    count += 1
            print(label, phase, group, len(sources), flush=True)
    finally:
        if events is not None:
            events.close()
    return count


def main():
    assert not (VERSION / 'FREEZE_DECLARATION.json').exists(), VERSION
    VERSION.mkdir(exist_ok=True)
    totals = {}
    for label, name in EXPERIMENT_NAMES.items():
        root = EXPERIMENTS / name
        assert read(root / 'COMPLETE.json')['passed']
        for source in sorted((root / 'repo').rglob('*')):
            if source.is_file() and '__pycache__' not in source.parts:
                copy(source, f'source/{name}/repo/{source.relative_to(root / "repo").as_posix()}')
        for source in sorted(root.glob('checkpoints*/*.pt')):
            copy(source, f'checkpoints/{label}/{source.name}')
        for source in sorted(root.iterdir()):
            if source.is_file() and source.suffix in ('.json', '.md') and not any(
                token in source.name.lower() for token in ('process', 'progress', 'failure')
            ):
                copy(source, f'evidence/{label}/{source.name}')
        for source in sorted((root / 'analysis').rglob('*')):
            if source.is_file():
                copy(source, f'analysis/{label}/{source.relative_to(root / "analysis").as_posix()}')
        for source in sorted((root / 'review_checks').rglob('*')):
            if source.is_file() and source.suffix in ('.json', '.md', '.py'):
                copy(source, f'evidence/{label}/review_checks/{source.relative_to(root / "review_checks").as_posix()}')
        receipts = []
        for phase in ('test', 'validation', 'training', 'smoke'):
            totals[f'{label}/{phase}'] = pack_results(root, label, phase)
            for source in sorted((root / phase).glob('**/*.json')):
                if source.name in ('CASE.json', 'COMPLETE.json'):
                    receipts.append(dict(path=source.relative_to(root).as_posix(), data=read(source)))
        target = VERSION / f'evidence/{label}/CASE_RECEIPTS.jsonl.gz'
        with gzip.open(target, 'wt', encoding='utf-8') as stream:
            for receipt in receipts:
                stream.write(json.dumps(receipt, ensure_ascii=False, separators=(',', ':')) + '\n')
        panel = root / 'ref_panel.pt'
        target = VERSION / f'training/{label}_ref_panel.pt.gz'
        with panel.open('rb') as source, gzip.open(target, 'wb') as output:
            shutil.copyfileobj(source, output)
        assert hashlib.sha256(gzip.decompress(target.read_bytes())).hexdigest() == sha(panel)
        TRANSFORMED.append(dict(path=target.relative_to(VERSION).as_posix(), source=str(panel), source_sha256=sha(panel)))
        for source in sorted((root / 'training').glob('**/session_rollout.pt')):
            RAW_TRAINING.append(dict(source=str(source), bytes=source.stat().st_size, sha256=sha(source)))
        print(label, 'complete', flush=True)
    previous = read(PUBLICATION / 'versions/sa5_v12_frozen_20261110/FREEZE_DECLARATION.json')
    selected = read(EXPERIMENTS / EXPERIMENT_NAMES['work1'] / 'SELECTED_CHECKPOINT.json')
    assert sha(VERSION / 'checkpoints/work1/cycle_8.pt') == selected['sha256']
    dependencies = []
    for expert in previous['experts']:
        assert sha(PUBLICATION / expert['path']) == expert['sha256']
        dependencies.append(expert)
    dump('FREEZE_DECLARATION.json', dict(
        version=VERSION.name, date='2026-11-21', previous_commit='242ac76c8c959537ecca7a4679dae6499de54ab3',
        deployed='checkpoints/work1/cycle_8.pt', deployed_sha256=selected['sha256'],
        experts=dependencies, formal_dimensions=[2, 3, 4, 5],
        goals={'2': [1, 2], '3': [0, 1, 2], '4': [0, 1, 2, 3], '5': [0, 1, 2, 3, 4]},
        reference_directions={'2': 100, '3': 91, '4': 120, '5': 126}, workers_per_batch=16,
        total_unique_test_runs=648, reused_test_runs=324, additional_test_runs=324,
        training_stop_reason='max_cycles_without_convergence', inference_weights_fixed=True,
    ))
    dump('evidence/SOURCE_FILES.json', dict(copied=COPIED, transformed=TRANSFORMED))
    dump('training/LOCAL_ROLLOUT_INDEX.json', dict(
        files=RAW_TRAINING, published_step_records=['work1_step_records.jsonl.gz', 'baselines_step_records.jsonl.gz'],
        description='Local tensor rollouts retain expert node features and replay tensors. Published step records retain the recorded actions and quality transitions.',
    ))
    dump('data/INPUT_ROLES.json', dict(
        frozen_version='../v5_step5_r2_frozen_20261102', fit='data/fit', validation='data/validation', test='data/test',
        counts={'fit': 180, 'validation': 45, 'test': 45},
        test_ids=[f'{n}-{d}-{t}' for n in (50, 150, 250) for d, t in ((0, 0), (1, 2), (2, 4))],
        seeds=[20261104, 20261105, 20261106],
        budgets={key: value for key, value in read(FROZEN / 'evaluation_source/eval_config.json')['solve_seconds_by_instance'].items()},
    ))
    versions = {}
    for name in ('torch', 'numpy', 'scipy', 'pymoo', 'moocore', 'psutil', 'networkx', 'torch-geometric'):
        versions[name] = importlib.metadata.version(name)
    dump('evidence/ARCHIVE_ENVIRONMENT.json', versions)
    dump('evidence/PACKING_COUNTS.json', totals)
    print(json.dumps(totals), flush=True)


if __name__ == '__main__':
    main()
