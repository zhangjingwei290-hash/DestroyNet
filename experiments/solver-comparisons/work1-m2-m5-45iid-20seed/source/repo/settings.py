"""Experiment protocol constants and read-only source locations."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
F = Path('D:/workspace/destroy-repair-V0.01-publication/versions/v5_step5_r2_frozen_20261102')
SOURCE = F / 'evaluation_source'
GOALS = {2: (1, 2), 3: (0, 1, 2), 4: (0, 1, 2, 3), 5: (0, 1, 2, 3, 4)}
PARTITIONS = {2: 99, 3: 12, 4: 7, 5: 5}
M_ORDER = (5, 2, 3, 4)
SCALES = (50, 150, 250)
TEST_IDS = tuple(f'{n}-{d}-{tw}' for n in SCALES for d in range(3) for tw in range(5))
TEST_SEEDS = tuple(range(20261104, 20261124))
ALL_METHODS = ('ours', 'dr_alns', 'alns', 'alns_t', 'nsga2', 'moead_ma')

BUDGETS = {
    '50-0-0': 19, '50-0-1': 22, '50-0-2': 24, '50-0-3': 32, '50-0-4': 23,
    '50-1-0': 19, '50-1-1': 22, '50-1-2': 24, '50-1-3': 32, '50-1-4': 20,
    '50-2-0': 20, '50-2-1': 24, '50-2-2': 25, '50-2-3': 30, '50-2-4': 25,
    '150-0-0': 64, '150-0-1': 74, '150-0-2': 80, '150-0-3': 97, '150-0-4': 69,
    '150-1-0': 53, '150-1-1': 62, '150-1-2': 71, '150-1-3': 100, '150-1-4': 76,
    '150-2-0': 56, '150-2-1': 66, '150-2-2': 70, '150-2-3': 100, '150-2-4': 72,
    '250-0-0': 131, '250-0-1': 140, '250-0-2': 162, '250-0-3': 186, '250-0-4': 138,
    '250-1-0': 119, '250-1-1': 127, '250-1-2': 165, '250-1-3': 201, '250-1-4': 158,
    '250-2-0': 120, '250-2-1': 126, '250-2-2': 144, '250-2-3': 173, '250-2-4': 171,
}

OURS_CHECKPOINT = ROOT.parent / 'sa5_work1_soft_expert_multi_m_20261114' / 'checkpoints' / 'cycle_8.pt'
OURS_SHA256 = '5cb073c55f00ed03c2260cc8b8898511720e647c0fcd4e92f83d780e6a2bd1cc'

DR_ALNS_CHECKPOINT = ROOT.parent / 'sa5_work1_full_baselines_multi_m_20261115' / 'checkpoints_dr_alns' / 'cycle_12.pt'
DR_ALNS_SHA256 = 'a110bb1db960c8c051bb0054707ebdd6db6a41677664a500a2b97804d3c8fd3c'

ALNS_T_PARAMS = {'name': 'medium', 'decay': 0.8, 'max_ratio': 0.6}

THREAD_ENV = dict.fromkeys(
    ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
     'NUMBA_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE'), '1')

# 16 directions per batch (matches Work 1 protocol); worker process count is configurable per lane.
WORKERS = 16

# 2 symmetric CPU islands for Ours (4 physical cores / 8 threads per lane: 1 parent core + 3 worker cores, 16 workers matching solo).
TWO_LANE_SPEC = (
    {'lane': 0, 'parent': [0, 1], 'workers': [2, 3, 4, 5, 6, 7], 'worker_procs': 16},
    {'lane': 1, 'parent': [8, 9], 'workers': [10, 11, 12, 13, 14, 15], 'worker_procs': 16},
)

# 4 symmetric CPU islands for baselines (2 physical cores / 4 threads per lane).
FOUR_LANE_SPEC = (
    {'lane': 0, 'parent': [0, 1, 2, 3], 'workers': [0, 1, 2, 3], 'worker_procs': 4},
    {'lane': 1, 'parent': [4, 5, 6, 7], 'workers': [4, 5, 6, 7], 'worker_procs': 4},
    {'lane': 2, 'parent': [8, 9, 10, 11], 'workers': [8, 9, 10, 11], 'worker_procs': 4},
    {'lane': 3, 'parent': [12, 13, 14, 15], 'workers': [12, 13, 14, 15], 'worker_procs': 4},
)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, data):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.tolist()), encoding='utf-8')
    tmp.replace(path)
