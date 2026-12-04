from campaign_common import ROOT,read,write,sha
from pathlib import Path
import gzip
plan=read(ROOT/'plan.json');frozen=Path(plan['frozen_package_root']);count=0
for iid in plan['test_ids']:
 assert sha(ROOT/'inputs'/f'{iid}.json')==plan['input_sha256'][iid]
 with gzip.open(frozen/'results/compact_reports/step5_stage2_r2'/f'{iid}.jsonl.gz','rt',encoding='utf-8') as f:
  for line in f:
   d=__import__('json').loads(line)['report'];assert d['iid']==iid and d['seed'] in plan['search_seeds'] and d['frozen_tensors_verified']
   row={k:d[k] for k in ['iid','seed','initial_population','budget_seconds','physical_offset','physical_scale','normalized_reference']}
   write(ROOT/'references/headers'/f"{iid}_seed{d['seed']}.json",row);count+=1
assert count==900
write(ROOT/'references/RECEIPT.json',dict(passed=True,paired_headers=900,frozen_package=str(frozen),freeze_declaration_sha256=sha(frozen/'FREEZE_DECLARATION.json'),r2_weight_bindings=read(frozen/'FREEZE_DECLARATION.json')['weights_sha256']))
print('Prepared900 frozen R2 full16-initial reference headers',flush=True)
