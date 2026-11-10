"""Validate the read-only completed subset and freeze its reuse receipts."""
from pathlib import Path
import json,sys,hashlib,ast
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'repo'))
from runner import write,plan,F
from audit import audit_result

def main():
 import psutil
 psutil.Process().cpu_affinity([14,15])
 p=plan();old=Path(p['reuse_source'])
 assert json.loads((old/'COMPLETE.json').read_text())['passed']
 assert json.loads((old/'analysis/AUDIT.json').read_text())['runs']==81
 for item in json.loads((old/'SOURCE_MANIFEST.json').read_text())['files']:
  path=Path(item['windows_path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],str(path)
 for path in (old/'repo').glob('*.py'):
  if path.name!='runner.py':assert path.read_bytes()==(R/'repo'/path.name).read_bytes(),path.name
 for iid,budget in p['budgets'].items():
  row=json.loads((F/f'data/test/{iid}.json').read_text());assert row['n_customers']==int(iid.split('-')[0])
 assert len(p['test_ids'])==45 and sum(p['budgets'].values())==3732
 assert p['search_seeds']==list(range(20261104,20261124))
 records=json.loads((old/'completed.json').read_text());assert len(records)==81
 receipts=[];initials={};seen=set()
 for ref in records:
  key=(ref['iid'],ref['seed'],ref['method']);assert key not in seen;seen.add(key)
  assert ref['iid'] in p['test_ids'] and ref['seed'] in p['search_seeds']
  path=Path(ref['path']);d=audit_result(path,ref['iid'],ref['seed'],p['budgets'][ref['iid']],ref['method'])
  pair=key[:2]
  if pair in initials:assert initials[pair]==d['initial_population']
  else:initials[pair]=d['initial_population']
  receipts.append(dict(**ref,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
 for path in list(R.glob('*.py'))+list((R/'repo').glob('*.py')):ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
 write(R/'REUSE_MANIFEST.json',dict(passed=True,runs=81,independent_physical_audit=True,common_initial_population=True,source=str(old),records=receipts))
 write(R/'reused_completed.json',records)
 write(R/'SMOKE.json',dict(passed=True,inherited_unchanged_algorithms=True,source=str(old/'SMOKE.json'),source_checks=json.loads((old/'SMOKE.json').read_text()),further_check='current-machine solo/dual throughput calibration before formal dispatch'))
 write(R/'PREFLIGHT.json',dict(passed=True,reused=81,new_searches=2619,total=2700,instances=45,seeds=p['search_seeds'],budgets_sum=3732,search_code_unchanged=True,physical=True,training=False))
 print(json.dumps(dict(passed=True,reused=81,new_searches=2619)),flush=True)
if __name__=='__main__':main()
