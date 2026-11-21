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
METHODS = ('ours', 'alns', 'vnd')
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
