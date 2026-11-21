# Work1 六方法正式结果

完整结果来自 9 个实例、3 个种子、4 种目标配置、6 个方法，共 648 次。324 次来自已完成 Work1 三方法实验，新增基线提供另 324 次；正式结果逐组核对共同初始种群、方向配置、预算、种子和权重。每个 M 使用独立目标空间和逐实例共同经验前沿。

| M | Ours 合并 HV | Ours 合并 IGD+ | Ours 单次 HV 均值 | Ours 单次 IGD+ 均值 |
|---:|---:|---:|---:|---:|
| 2 | 0.798493 | 0.017861 | 0.770488 | 0.037385 |
| 3 | 0.766178 | 0.022704 | 0.718536 | 0.056119 |
| 4 | 0.844615 | 0.011910 | 0.804390 | 0.034908 |
| 5 | 0.889946 | 0.022076 | 0.838769 | 0.044862 |

M=2 的 Single-DPR 合并 HV/IGD+ 为 0.809604/0.013700，Ours 单次指标均值更好。M=5 的 Single-DPR 单次 HV/IGD+ 为 0.841170/0.042416，Ours 的多种子合并档案指标更好。M=3、4 的 Ours 在这四项宏平均质量指标上均排名第一。逐实例差异、显著性和两种统计口径保留在原表中。

- [跨 M 六方法总表](analysis/baselines/CROSS_M_SUMMARY.md)
- [M=2 报告](analysis/baselines/by_m/M2/REPORT.md)
- [M=3 报告](analysis/baselines/by_m/M3/REPORT.md)
- [M=4 报告](analysis/baselines/by_m/M4/REPORT.md)
- [M=5 报告](analysis/baselines/by_m/M5/REPORT.md)

每个目标配置目录提供 `macro.csv`、`per_instance.csv`、`per_run.csv`、`behavior.csv`、`all_pairs_tests.csv`、`paired_tests_vs_ours.csv`、`reference.json` 与 `AUDIT.json`。统计按多种子合并档案和单次运行均值两种口径分别计算，以实例为配对单位实施双侧精确 Wilcoxon，并报告 Ours 对五个基线的 Holm 校正。

Single-DPR 是本模型均匀专家融合与零残差的消融。DR-ALNS-adapted 是标量 MLP 状态、离散破坏与粒度和修复三头策略，沿用共同七步 SA，因此方法名保留 adapted。NSGA-III-ALNS 是共享局搜下的参考线环境选择适配。算法与外部原方法的区别见 [六方法协议](evidence/baselines/PROTOCOL.md)。

零跨度目标在 `reference.json` 的 `zero_coordinates` 中逐例披露。M=2、3 的 `50-2-4` 共同参考前沿在所有活跃目标上为单点；M=4、5 的部分宽时间窗实例存在恒定等待或延误。归一化对六方法统一处理这些坐标。各 M 的 HV 和 IGD+ 数值在本目标配置的共同参考下解释。
