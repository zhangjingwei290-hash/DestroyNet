from pathlib import Path
import json,csv,shutil,statistics,math,hashlib
R=Path('D:/workspace/fuxian/DPR/runs/experiments/v5_vnd_randomq45_20seed_20261102');A=R/'analysis/vnd';O=Path(__file__).parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
audit=read(A/'AUDIT.json');assert audit['passed'] and audit['derived_metrics']==3600 and audit['new_solver_searches']==0
s=read(A/'summary.json');assert s['methods']==['heuristic','alns_tuned','step5_stage2_r2','vnd']
with (A/'per_run_metrics.csv').open(encoding='utf-8-sig') as f:runs=list(csv.DictReader(f))
with (A/'main_table.csv').open(encoding='utf-8-sig') as f:table=list(csv.DictReader(f))
assert len(runs)==3600 and len(table)==180 and len({x['seed'] for x in runs})==20 and len({x['iid'] for x in runs})==45
names={'heuristic':'MOEA/D–ALNS','alns_tuned':'MOEA/D–ALNS-T','step5_stage2_r2':'MOEA/D–DPR（R2）','vnd':'MOEA/D–VND'}
primary=[t for t in s['tests'] if t['aggregation']=='own_seed_mean'];supp=[t for t in s['tests'] if t['aggregation']=='pooled']
# Independent aggregation checks from per-run metric table.
for m in s['methods']:
 for k in ['hv','igd_plus']:
  avg=statistics.mean(float(r[k]) for r in runs if r['method']==m)
  rec=next(r for r in s['macro'] if r['scope']=='overall' and r['method']==m)
  assert math.isclose(avg,rec['own_seed_'+k+'_mean'],abs_tol=1e-12)
lines=['# VND完整45实例×20seed：论文主口径比较','','VND900次搜索和20seed原始物理审计全部完成。本表只读复用冻结的R2及两种ALNS各900次结果，四方法采用同一逐实例共同经验非支配参考；各seed自己的档案独立计算HV/IGD+，再取20seed均值。不同参考集合下绝对值不直接比较。','','|方法|经验HV↑|IGD+↓|','|---|---:|---:|']
for r in s['macro']:
 if r['scope']=='overall':lines.append(f"|{names[r['method']]}|{r['own_seed_hv_mean']:.8f} ± {r['macro_seed_hv_sample_sd']:.8f}|{r['own_seed_igd_plus_mean']:.8f} ± {r['macro_seed_igd_plus_sample_sd']:.8f}|")
lines+=['','总体均值对45IID等权；±为20个seed的完整45IID宏观均值之间样本SD。逐实例表中的SD则是该实例20seed的SD。','','|R2对照方法|指标|实例胜/平/负|R+|R−|双侧精确p|Holm6 p|结果|','|---|---|---|---:|---:|---:|---:|---|']
for t in primary:
 if t['scope']=='overall':lines.append(f"|{names[t['baseline']]}|{t['metric']}|{t['iid_wins']}/{t['iid_ties']}/{t['iid_losses']}|{t['R_plus']:.1f}|{t['R_minus']:.1f}|{t['p']:.10g}|{t['p_holm']:.10g}|{'显著优于' if t['p_holm']<.05 and t['rank_biserial']>0 else ('显著较差' if t['p_holm']<.05 else '未达显著')}|")
lines+=['','检验采用45个IID各自的20seed均值构成配对数据，双侧精确Wilcoxon符号秩检验；各scope内R2对三个对照×两个指标构成Holm6家族。不是把900次运行当独立样本的秩和检验。累计20seed档案指标另列于原报告，不与本表混报。','','|规模|方法|HV↑|IGD+↓|','|---|---|---:|---:|']
for r in s['macro']:
 if r['scope']!='overall':lines.append(f"|{r['scope']}|{names[r['method']]}|{r['own_seed_hv_mean']:.8f}|{r['own_seed_igd_plus_mean']:.8f}|")
lines+=['','原始报告：'+str(A/'REPORT.md'),'逐实例20seed均值/样本SD：main_table.csv；完整单seed指标：per_run_metrics.csv；完整两口径检验：comparisons.csv。','','## 结论边界','','VND为原邻域实现、统一总预算和局搜调用上限下的完整求解器对照；外层固定物理标量与pymoo替换不同于R2动态标量与gainTop2，不能归因于单一神经移除机制。大规模VND的邻域扫描覆盖诊断见独立vnd_scaling_audit_20261103，预算不因结果调整。','','工程披露：第二seed原审计浮点运算顺序已修复并保留证据；VND900及原始审计完成后，报告入口因缺少baseline_summary模块停止。模块按原ALNS-T源码SHA逐字节恢复，报告与随机q队列单独续接；没有重新搜索VND，也没有修改求解预算、接受阈值或统计函数。','','随机比例消融仍在单独顺序执行，尚未完成时不纳入该表。']
(O/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
for f in ['main_table.csv','per_run_metrics.csv','comparisons.csv','macro.csv']:shutil.copyfile(A/f,O/f)
paper=dict(methods=s['methods'],search_seeds=sorted({int(x['seed']) for x in runs}),primary='own-seed empirical HV/IGD+ mean/sampleSD',macro=s['macro'],primary_tests=primary,supplementary_pooled_tests=supp,source_manifest_sha256=s['source_manifest_sha256'],new_solver_searches=0)
(O/'paper_summary.json').write_text(json.dumps(paper,ensure_ascii=False,indent=2),encoding='utf-8');(O/'AUDIT.json').write_text(json.dumps(dict(passed=True,original_statistical_audit=audit,independent_macro_aggregation=True,metrics=3600,iid_rows=180,new_searches=0),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(macro=[r for r in s['macro'] if r['scope']=='overall'],tests=[t for t in primary if t['scope']=='overall']),ensure_ascii=False))
