# 实验索引

## 跨目标数求解器对比

Work1 Cycle 8 与 DR-ALNS-adapted、ALNS、ALNS-T、NSGA-II、MOEA/D-MA 对比。每个目标数 45 个实例 × 20 种子，经 Cai2026 表 3 逐例限时。[总表](../versions/comparison_results_frozen_20261204/work1_full45/analysis/CROSS_M_SUMMARY.md) · [原始档案](../versions/comparison_results_frozen_20261204/work1_full45/results) · [运行协议](../versions/comparison_results_frozen_20261204/work1_full45/evidence/PROTOCOL.md)

| 目标数 | 逐目标数报告 | 原始结果定位 |
|---|---|---|
| 2 | [M2](../versions/comparison_results_frozen_20261204/work1_full45/analysis/by_m/M2/REPORT.md) | [M2 档案](../versions/comparison_results_frozen_20261204/work1_full45/results/M2) |
| 3 | [M3](../versions/comparison_results_frozen_20261204/work1_full45/analysis/by_m/M3/REPORT.md) | [M3 档案](../versions/comparison_results_frozen_20261204/work1_full45/results/M3) |
| 4 | [M4](../versions/comparison_results_frozen_20261204/work1_full45/analysis/by_m/M4/REPORT.md) | [M4 档案](../versions/comparison_results_frozen_20261204/work1_full45/results/M4) |
| 5 | [M5](../versions/comparison_results_frozen_20261204/work1_full45/analysis/by_m/M5/REPORT.md) | [M5 档案](../versions/comparison_results_frozen_20261204/work1_full45/results/M5) |

## 五目标历史求解器对比

| 实验 | 范围与口径 | 入口 |
|---|---|---|
| R2 / ALNS / ALNS-T / VND | 45 × 20，旧逐实例预算 114–407 秒 | [四方法统计](../versions/comparison_results_frozen_20261204/r2_five_objective/analysis) · [R2/ALNS/ALNS-T 档案](../versions/v5_step5_r2_frozen_20261102/results/compact_reports) · [VND 档案](../versions/comparison_results_frozen_20261204/r2_five_objective/results/vnd) |
| V12 Cycle 4 / ALNS / VND | 45 × 20，Cai2026 表 3 逐实例预算 | [三方法报告](../versions/sa5_v12_frozen_20261110/analysis/benchmark_45x20/REPORT.md) · [原始档案](../versions/sa5_v12_frozen_20261110/results/benchmark_45x20) |
| V5 / ALNS | 45 × 20，旧逐实例预算 114–407 秒 | [报告和统计口径](../docs/RESULTS.md) · [结果工件](../versions/v5/results) |

## 消融对比

| 实验 | 范围 | 入口 |
|---|---|---|
| V12 三项机理消融 | 五目标 45 × 3，去自适应粒度、去耦合修复、仅点级破坏 | [消融报告](../versions/comparison_results_frozen_20261204/v12_five_objective_ablation/analysis/ablation_summary/REPORT.md) · [逐实例档案](../versions/comparison_results_frozen_20261204/v12_five_objective_ablation/results) |
| Work1 Single-DPR | 2–5 目标，各 9 × 3，位于早期开发对照队列 | [开发期报告与方法说明](../versions/work1_multi_m_frozen_20261121/RESULTS.md) · [基线档案](../versions/work1_multi_m_frozen_20261121/results/baselines) |

## 外部离线对照

V12 对 DBMT、HEMT、ALSC-MMA、MDLS 等基线，以及 Work1 与 HEMT、DBMT 的离线评估，按原预算和统计口径分别归档。[报告、统计表和计算脚本](../versions/comparison_results_frozen_20261204/external_comparisons)

小规模试验见[模型版本记录](../versions/README.md)。大体积原样备份见 [GitHub Releases](https://github.com/zhangjingwei290-hash/DestroyNet/releases)，每个 Release 按随附清单和恢复说明使用。
