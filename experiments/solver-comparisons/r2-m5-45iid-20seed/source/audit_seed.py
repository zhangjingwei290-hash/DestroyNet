"""Independent archive, initial, scalar and executed action audit; no policy weights."""
from campaign_common import ROOT,read,write,sha,check_lock,header,paths,source_manifest_path
import argparse,math,time
import psutil,numpy as np
psutil.Process().cpu_affinity([14,15])
from run import load_config
from bench import Pool

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['vnd','alns_random_q'],required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();check_lock();plan=read(ROOT/'plan.json');cfg=load_config(ROOT/'eval_config.json');cfg.project_root=str(ROOT/'physical');pool=Pool(cfg,plan)
 ids=plan['smoke']['iids'] if a.smoke else plan['test_ids'];files=[];points=initials=records=0
 for iid in ids:
  raw,compact=paths(a.method,iid,a.seed,a.smoke);d=read(raw);small=read(compact);n=int(iid.split('-')[0]);inst,row,box,qs=pool.load(iid)
  assert (d['iid'],d['seed'],d['method'])==(iid,a.seed,a.method) and d['technical_smoke']==a.smoke and not d['gpu_used'] and not d['neural_weights_loaded']
  assert small['raw_bytes']==raw.stat().st_size and small['raw_sha256']==sha(raw) and small['archive']==d['archive']
  original_manifest=sha(ROOT/'SOURCE_MANIFEST.json')
  if d['source_manifest_sha256']==original_manifest:
   history=read(ROOT/'engineering/audit_vnd_seed20261025_20261102T091211Z/HISTORICAL_BOUNDARIES.json')
   assert history['original_source_manifest_sha256']==original_manifest
   boundary=history['files'][raw.relative_to(ROOT).as_posix()]
   assert small['raw_sha256']==boundary['raw_sha256'] and raw.stat().st_size==boundary['raw_bytes']
   assert sha(compact)==boundary['compact_sha256']
  else:
   assert d['source_manifest_sha256']==sha(source_manifest_path())
   assert d['original_source_manifest_sha256']==original_manifest
  if not a.smoke:
   ref=header(iid,a.seed)
   for k in ['initial_population','budget_seconds','physical_offset','physical_scale','normalized_reference']:assert d[k]==ref[k],k
  else:assert d['budget_seconds']==16
  assert len(d['initial_population']['routes'])==len(d['initial_population']['objectives'])==16
  for routes,F in list(zip(d['initial_population']['routes'],d['initial_population']['objectives']))+[(x['routes'],x['objectives']) for x in d['archive']]:
   sol=pool.api.Solution([pool.api.Route(list(r)) for r in routes]);assert pool.api.feasible(sol,inst);np.testing.assert_allclose(pool.api.evaluate(sol,inst).to_array(),F,atol=1e-7,rtol=0)
  initials+=16;points+=len(d['archive']);assert len(d['per_direction'])==16
  dirs={r['direction']:r for r in d['per_direction']}
  for r in d['records']:
   weight=dirs[r['direction']]['weight']
   def scalar(F):
    # Match base_environment.score exactly: normalize before multiplying weights.
    z=np.asarray(weight)*((np.asarray(F)-d['physical_offset'])/d['physical_scale']);return float(z.max()+.05*z.sum())
   before=scalar(r['before_objectives']);after=scalar(r['current_objectives'])
   if r['accepted']:assert after<before and math.isclose(before-after,r['reward'],rel_tol=1e-8,abs_tol=1e-9)
   else:assert r['reward']==0 and r['current_objectives']==r['before_objectives']
   assert r['local_budget']<=min(10,d['budget_seconds']/16)+1e-8
   if a.method=='alns_random_q':
    slot=r['random_q_slot'];rho=plan['random_q_ratios'][slot];assert r['q']==qs[slot] and r['random_q_nominal_ratio']==rho
    assert len(r['removed'])==len(set(r['removed']))==r['q'] and all(1<=c<=n for c in r['removed'])
    assert r['destroy_dense_index']==r['random_q_destroy_kind']*8+slot
   records+=1
  if a.method=='alns_random_q':assert sum(x['executed'] for x in d['q_ablation']['directions'])==len(d['records'])
  else:
   for x in d['vnd_audits']:
    for c in x['counters'].values():assert c['attempts']==c['infeasible']+c['feasible']+c['late'] and c['accepted']<=c['feasible']
  files.append(dict(iid=iid,seed=a.seed,raw=str(raw),raw_sha256=small['raw_sha256'],compact=str(compact),compact_sha256=sha(compact)))
 out=ROOT/('technical_smoke' if a.smoke else 'evaluation')/a.method
 write(out/'audits'/f'seed_{a.seed}.json',dict(passed=True,method=a.method,seed=a.seed,runs=len(files),smoke=a.smoke,initials=initials,archive_points=points,recorded_actions=records,files=files,checked_unix=time.time(),audit_source_manifest_sha256=sha(source_manifest_path()),original_source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),engineering_repair='scalar_normalize_before_weight; unchanged strict gain and reward tolerances'))
 print(dict(passed=True,method=a.method,seed=a.seed,runs=len(files),points=points,records=records),flush=True)
if __name__=='__main__':main()
