"""Explicit same-host frozen-policy benchmark; no training or automatic restarts."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy
import hashlib
import importlib.metadata
import json
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'repo'))
import numpy as np
import psutil
import torch
import moocore
from run import load_config
from solver.config import q_values
from solver.data import project_api


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    def convert(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        raise TypeError(type(value).__name__)
    with tmp.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, default=convert, separators=(',', ':'))
    for i in range(4):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 3: raise
            time.sleep(.1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_report(path, report):
    """Stream the full raw report, retaining a small analysis sidecar separately."""
    path = Path(path)
    write(path, report)
    compact = {k:v for k,v in report.items() if k not in ('records','variation_events','vnd_audits')}
    compact['raw_bytes'] = path.stat().st_size
    write(ROOT/'metric_inputs'/path.parent.name/path.name, compact)


def read_report(path):
    path = Path(path)
    sidecar = ROOT/'metric_inputs'/path.parent.name/path.name
    if not sidecar.exists(): return read(path)
    result = read(sidecar)
    if result['raw_bytes'] != path.stat().st_size: raise ValueError('Raw/sidecar size mismatch')
    return result


def comparison_header(report):
    return {k:report[k] for k in ('iid','seed','method','checkpoint_sha256','initial_population',
            'budget_seconds','physical_offset','physical_scale','normalized_reference')}


class Pool:
    def __init__(self, cfg, plan):
        self.api = project_api(ROOT/'physical')
        self.boxes = read(ROOT/'boxes.json')
        self.ids = plan['test_ids']+plan['development_ids']
        self.cache = {}
    def load(self, iid):
        if iid not in self.ids: raise ValueError('IID outside declared pilot')
        if iid not in self.cache:
            row = read(ROOT/'inputs'/f'{iid}.json')
            expected = 'validation' if iid.startswith('v5p_validation_') else 'test'
            if row['instance_id'] != iid or row['split'] != expected: raise ValueError('Input identity/split mismatch')
            inst = self.api.instance(row)
            source = self.api.Solution([self.api.Route(list(r)) for r in row['source_solution']])
            if not self.api.feasible(source, inst): raise ValueError('Infeasible source')
            self.cache[iid] = inst, row, copy.deepcopy(self.boxes[iid]), q_values(inst.n_customers)
        return self.cache[iid]


def setup(load_model=False):
    plan = read(ROOT/'plan.json')
    if (ROOT/'launch.json').exists() and read(ROOT/'launch.json').get('plan_sha256') != sha(ROOT/'plan.json'):
        raise ValueError('Execution plan changed after launch')
    torch.set_num_threads(1)
    psutil.Process().cpu_affinity(plan['cpu_affinity'])
    cfg = load_config(ROOT/'eval_config.json')
    cfg.project_root = str(ROOT/'physical')
    if sha(ROOT/'checkpoints/meta_complete.pt') != plan['checkpoint_sha256']: raise ValueError('Changed checkpoint')
    for iid, digest in plan['input_sha256'].items():
        if sha(ROOT/'inputs'/f'{iid}.json') != digest: raise ValueError('Changed input '+iid)
    manifest = ROOT/'source_manifest.json'
    if manifest.exists():
        for name, digest in read(manifest).items():
            if sha(ROOT/name) != digest: raise ValueError('Changed experiment source '+name)
    pool = Pool(cfg, plan)
    if load_model:raise RuntimeError('This campaign is CPU ALNS only; never load a neural model')
    model=None
    return cfg, pool, model, plan


def reset(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def initial(search):
    return dict(routes=[copy.deepcopy(p.X[0].routes) for p in search.algorithm.pop],
                objectives=[p.F.tolist() for p in search.algorithm.pop])


def resources():
    p = psutil.Process()
    battery = psutil.sensors_battery()
    return dict(time=time.time(), available_ram_gb=psutil.virtual_memory().available/1024**3,
        rss_gb=p.memory_info().rss/1024**3, cpu_seconds=sum(p.cpu_times()[:2]), affinity=p.cpu_affinity(),
        battery=None if battery is None else dict(percent=battery.percent, plugged=battery.power_plugged))


def memory_gate():
    state = resources()
    if state['available_ram_gb'] < 1.5: raise RuntimeError('Insufficient free RAM; dispatch stopped '+json.dumps(state))
    return state


def one(cfg, pool, model, plan, method, iid, seed, parameters, seconds=None):
    from baseline_search import BenchmarkSearch
    reset(seed)
    s = BenchmarkSearch(pool, iid, cfg, seed, [model]*16 if method == 'v5_meta_frozen' else None,
                        method=method, parameters=parameters, seconds=seconds)
    start = initial(s)
    s.run()
    result = s.report()
    result.update(initial_population=start, checkpoint_sha256=plan['checkpoint_sha256'],
                  scope=plan['scope'], hardware='same desktop as reused frozen V5; CPU-only ALNS',
                  resource_snapshot=resources())
    del s
    return result


def assert_block(rows):
    first = rows[0]
    for row in rows[1:]:
        for key in ('initial_population', 'budget_seconds', 'physical_offset', 'physical_scale', 'normalized_reference'):
            if row[key] != first[key]: raise ValueError('Comparison mismatch '+key)


def metric_geometry(rows):
    points = np.unique(np.concatenate([np.asarray([p['objectives'] for p in r['archive']]) for r in rows]), axis=0)
    pf = points[moocore.is_nondominated(points)]
    ideal, nadir = pf.min(0), pf.max(0)
    span = nadir-ideal
    zero = span/np.asarray(rows[0]['physical_scale']) <= 1e-12
    safe = np.where(zero, 1., span)
    transform = lambda a: np.where(zero, 0., (a-ideal)/safe)
    return transform, transform(pf), dict(ideal=ideal.tolist(), nadir=nadir.tolist(), zero_span_objectives=np.flatnonzero(zero).tolist(), reference=[1.1]*5)


