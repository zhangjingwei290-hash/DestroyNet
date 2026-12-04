# 正式对比实验归档 · 2026-12-04

[本轮变更与实测结果](RELEASE_NOTES.md) · [模型版本索引](../README.md)

| 实验 | 模型、算例和预算 | 方法与结果 |
|---|---|---|
| Work1 跨维度全量 | Cycle 8，同一权重用于 M=2、3、4、5。45 例 × 20 种子，Cai 2026 表 3 逐例 19–201 秒 | Ours、DR-ALNS-adapted、ALNS、ALNS-T、NSGA-II、MOEA/D-MA，共 21,600 次。[总表](work1_full45/analysis/CROSS_M_SUMMARY.md) |
| Step5 R2 五目标 | R2，45 例 × 20 种子，原逐例 114–407 秒，搜索种子 20261024–20261043 | R2、ALNS、ALNS-T、VND，共 3,600 次的四方法报告。[论文统计表](r2_five_objective/paper_summary/REPORT.md) |
| V12 五目标 | V12 Cycle 4，45 例 × 20 种子，Cai 表 3 短预算 | V12、ALNS、VND，共 2,700 次。该套结果已在 [V12 封版](../sa5_v12_frozen_20261110/README.md)归档。 |
| V12 五目标机理消融 | V12 Cycle 4，45 例 × 3 种子，Cai 表 3 短预算 | 去自适应粒度、去协同修复、仅点级破坏。405 次消融和 135 份复用完整模型。[报告](v12_five_objective_ablation/analysis/ablation_summary/REPORT.md) |
| Work1 开发期六方法 | Work1 Cycle 8，9 例 × 3 种子 × 4 种目标配置，冻结逐例预算 | 含 Single-DPR、NSGA-III-ALNS、VND，共 648 次。[原封版](../work1_multi_m_frozen_20261121/RESULTS.md) |

## 源码、权重与训练

- [全量评测代码](work1_full45/source/repo)含协调器、目标投影、MOEA/D-DRA、六方法入口和报表代码。[协议](work1_full45/evidence/PROTOCOL.md)记录目标配置、预算及 CPU 并行。Ours 使用每路 4 个物理核，Stage 2 的五种基线使用每路 2 个物理核。
- [Work1 网络、训练、验证与权重](../work1_multi_m_frozen_20261121/README.md)包含目标集合注意力、软专家融合、PPO、独立验证和锁定的 Cycle 8。DR-ALNS-adapted 使用同一封版的 Cycle 12。[共享 16 个专家、物理实现及实例数据](../v5_step5_r2_frozen_20261102/README.md)位于 Step5 R2 封版。
- [旧五目标 VND 源码](r2_five_objective/source)与本次补齐的 900 份 VND 整理档案配套。R2、ALNS、ALNS-T 各 900 份档案位于 [Step5 R2 原档案](../v5_step5_r2_frozen_20261102/results/compact_reports)，分别使用目录名 `step5_stage2_r2`、`heuristic`、`alns_tuned`。

代码保留原实验的路径配置。移机运行时，在独立运行副本中将 `settings.py` 的冻结版本根目录和两份检查点路径指向本仓库对应工件，并按机器设置 CPU 亲和。离线读取结果可直接使用 Python 的 `gzip.open(..., "rt", encoding="utf-8")` 和逐行 `json.loads`。

## 结果文件

全量原始结果以 gzip JSONL 分片保存。每行包含源文件相对路径、原文件 SHA256 和结果对象。保留完整最终档案的路线和五目标，以及原结果中的预算、初始种群和求解统计。旧 VND 整理档案省略进程身份字段。运行进程状态和原始求解日志保存在实验机。

- [全量 Work1 分维度结果](work1_full45/results)按 M 和实例分片，原始统计表保留单次均值、合并指标和配对检验。[完成凭证](work1_full45/evidence/COMPLETE.json)
- [旧 VND 档案](r2_five_objective/results/vnd)按实例分片。[四方法统计](r2_five_objective/analysis)保留 3,600 条逐次指标。
- [V12 三项消融档案](v12_five_objective_ablation/results)按实例分片，附[消融源码](v12_five_objective_ablation/source)和[初始种群参考](v12_five_objective_ablation/initial_references)。M=2–5 的 Single-DPR 对照见上表的 Work1 开发期封版。
- [外部离线对照](external_comparisons)包含 V12 对梁飚基线的七方法与六方法报表、Work1 对 HEMT 的 45 例 HV、IGD、IGD+ 与配对 Wilcoxon，以及 Work1 对 DBMT 的 HV。外部方法的原始归档来源见报表和统计脚本，发布件保存派生统计。DBMT 使用固定 200 代。HEMT 归档与 Work1 的 `250-1-4` 任务名义预算相差 5 秒。

各实验按模型、方法集合、预算和统计参考解释。封存核验见 [VERIFICATION.json](VERIFICATION.json)，打包入口见 [build_comparison_archive.py](../../tools/build_comparison_archive.py)。
