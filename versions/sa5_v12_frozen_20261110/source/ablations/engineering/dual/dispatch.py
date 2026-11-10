"""Run two resource-pinned case queues with one writer for the result ledger."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys
import traceback

E=Path(__file__).resolve().parent
sys.path.insert(0,str(E.parents[1]))
from coordinator import (R, M, F, METHODS, audit_result, archived_full, load, write,
                         plan, predecessor_complete, read, psutil, subprocess, json)
from reports import aggregate

LANES=(([6,7],list(range(8,14))),([14,15],list(range(6))))

def case_run(iid,seed,budget,gate,archived,lane):
    full,initial=archived_full(iid,seed,budget,archived)
    case=R/'formal'/str(seed)/iid
    case.mkdir(parents=True,exist_ok=True)
    methods=METHODS[1:] if full else METHODS
    missing=[m for m in methods if not (case/'results'/f'{m}.json').exists()]
    if missing:
        for method in methods:
            path=case/'results'/f'{method}.json'
            if path.exists():
                d=audit_result(path,iid,seed,budget,method)
                if initial is None: initial=d['initial_population']
                assert initial==d['initial_population']
        parent,workers=LANES[lane]
        env=dict(os.environ,CASE_ROOT=str(case),CASE_IID=iid,CASE_SEED=str(seed),
                 CASE_SECONDS=str(budget),METHODS=json.dumps(missing),METHOD_WEIGHTS='{}',
                 STAGE_MANIFEST=str(E/'SOURCE_MANIFEST.json'),CHECKPOINT_ROOT=str(F/'checkpoints'),
                 DATA_SPLIT='test',GATE_PATH=gate,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(R/'repo'),
                 PARENT_CPUS=json.dumps(parent),WORKER_CPUS=json.dumps(workers))
        for key in ('SESSION_ROLLOUT','TRAIN_CAPTURE','SEGMENTED','INITIAL_REFERENCE'):
            env.pop(key,None)
        if initial is not None:
            write(case/'initial_reference.json',initial)
            env['INITIAL_REFERENCE']=str(case/'initial_reference.json')
        with (case/'stdout.log').open('ab') as out,(case/'stderr.log').open('ab') as err:
            subprocess.run([sys.executable,'-B','-X','utf8',str(E/'evaluate_case.py')],cwd=R,
                           env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
    records=[full] if full else []
    for method in methods:
        path=case/'results'/f'{method}.json'
        d=audit_result(path,iid,seed,budget,method)
        if initial is None:initial=d['initial_population']
        assert initial==d['initial_population']
        records.append(dict(iid=iid,seed=seed,method=method,path=str(path)))
    return records

def main():
    assert predecessor_complete() and load(R/'SMOKE.json')['passed']
    assert os.environ['FORMAL_CONFIRMED']=='1'
    ids,seeds,budgets,gate=plan()
    seeds=load(R/'formal_launch.json')['seeds']
    archived={(x['iid'],x['seed']):Path(x['path']) for x in load(M/'completed.json') if x['method']=='ours_v12'}
    ledger=R/'completed.json'
    records=load(ledger) if ledger.exists() else []
    done={(r['iid'],r['seed'],r['method']) for r in records}
    lock=R/'formal.lock'
    with lock.open('x',encoding='utf8') as f:f.write(str(os.getpid()))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for seed in seeds:
                pending=[i for i in ids if any((i,seed,m) not in done for m in METHODS)]
                for i in range(0,len(pending),2):
                    jobs=[]
                    for lane,iid in enumerate(pending[i:i+2]):
                        jobs.append(pool.submit(case_run,iid,seed,budgets[iid],gate,archived,lane))
                    for job in jobs:
                        for r in job.result():
                            key=r['iid'],r['seed'],r['method']
                            if key not in done:
                                records.append(r)
                                done.add(key)
                        write(ledger,records)
                aggregate([r for r in records if r['seed'] in seeds[:seeds.index(seed)+1]],R/'analysis')
        assert len(records)==540
        write(E/'COMPLETE.json',dict(passed=True,runs=len(records)))
    finally:
        lock.unlink()

if __name__=='__main__':
    try:main()
    except BaseException:
        write(E/'FAILURE.json',dict(error=traceback.format_exc()))
        raise
