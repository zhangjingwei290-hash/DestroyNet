"""Experiment protocol constants and read-only source locations."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
F = Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')
SOURCE = F / 'evaluation_source'
GOALS = {2: (1, 2), 3: (0, 1, 2), 4: (0, 1, 2, 3), 5: (0, 1, 2, 3, 4)}
PARTITIONS = {2: 99, 3: 12, 4: 7, 5: 5}
SCALES = (50, 150, 250)
TEST_IDS = tuple(f'{n}-{d}-{tw}' for n in SCALES for d, tw in ((0, 0), (1, 2), (2, 4)))
TEST_SEEDS = (20261104, 20261105, 20261106)
REUSED_METHODS = ('ours', 'alns', 'vnd')
NEW_TEST_METHODS = ('dr_alns', 'single_dpr', 'nsga3_alns')
ALL_METHODS = ('ours', 'dr_alns', 'single_dpr', 'alns', 'nsga3_alns', 'vnd')
WORK1 = ROOT.parent / 'sa5_work1_soft_expert_multi_m_20261114'
WORK1_SHA256 = '5cb073c55f00ed03c2260cc8b8898511720e647c0fcd4e92f83d780e6a2bd1cc'
THREAD_ENV = dict.fromkeys(('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                            'NUMBA_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE'), '1')
THREAD_ENV.update(PARENT_AFFINITY='[6,7]', WORKER_CPUS='[8,9,10,11,12,13]')
MIN_CYCLES, MAX_CYCLES = 8, 12
TRAIN_SECONDS = 180.
VALIDATION_SECONDS = 30.
TRAIN_SEED = 20261114
WORKERS = 16


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.tolist()), encoding='utf-8')
    tmp.replace(path)
