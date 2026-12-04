# DestroyNet

面向多目标带时间窗车辆路径问题的神经破坏与启发式修复项目。当前模型是 **Work1 Cycle 8**，同一套权重用于 2、3、4、5 目标配置。

| 想找什么 | 从这里进入 |
|---|---|
| 每一版做了什么、效果如何 | [模型版本与变更记录](versions/README.md) |
| 最新网络、训练和部署权重 | [Work1 Cycle 8](versions/work1_multi_m_frozen_20261121/README.md) |
| 求解器、消融、历史基线对比 | [实验索引](experiments/README.md) |
| 大体积原始数据备份 | [GitHub Releases](https://github.com/zhangjingwei290-hash/DestroyNet/releases) |
| 文件夹分工和命名规则 | [仓库管理约定](docs/REPOSITORY_LAYOUT.md) |

## 当前主要结果

Work1 六方法全量对比覆盖 **4 种目标配置 × 45 个实例 × 20 个种子**，共 **21,600 次运行**。全量研究的每个目标数 (M) 独立构建共同参考前沿。完整表区分合并档案指标和单次运行均值，并给出配对检验。[跨目标数总表](versions/comparison_results_frozen_20261204/work1_full45/analysis/CROSS_M_SUMMARY.md)

旧版五目标 **R2 / ALNS / ALNS-T / VND**、**V12 / ALNS / VND**，以及 V12 三项机理消融各自有独立入口和预算说明。[查找五目标历史对照](experiments/README.md#五目标历史求解器对比)

## 复现资料

- [Work1 网络与参考方向](versions/work1_multi_m_frozen_20261121/ARCHITECTURE.md) · [训练与选权](versions/work1_multi_m_frozen_20261121/TRAINING.md) · [工件与依赖](versions/work1_multi_m_frozen_20261121/ARTIFACTS.md)
- [早期架构](docs/ARCHITECTURE.md) · [早期训练](docs/TRAINING.md) · [早期结果](docs/RESULTS.md) · [历史工件](docs/ARTIFACTS.md)
- [上游 DPR](https://github.com/water-mirror/DPR) · [上游许可](third_party/DPR_LICENSE)
