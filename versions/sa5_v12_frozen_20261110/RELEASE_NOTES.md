# SA5 V12 Cycle 4 · 条件粒度与耦合修复

**本轮工作**　相对 V9，局搜上限从五步扩到七步，粒度改为约 1%–60% 的对数尺度并按模式控制。增加末路径精确截取，按模式、粒度和步次选择修复算子。训练拆开 Critic 和 Gate 优化，采用多步回报及 KL 保护。

**实测结果**　Cai2026 表 3 预算下，45 实例 × 20 种子。V12 的总体 HV / IGD+ 为 0.83051 / 0.06364，ALNS 为 0.80212 / 0.08014。N=50 的平均 HV 低于 ALNS（0.97928 对 0.98393），N=150、250 的平均 HV 高于 ALNS。后续 45 × 3 的三项机理消融见独立报告。

[版本差异](CHANGES_FROM_V9.md) · [训练](TRAINING.md) · [正式对比](analysis/benchmark_45x20/REPORT.md) · [消融](../comparison_results_frozen_20261204/v12_five_objective_ablation/analysis/ablation_summary/REPORT.md)
