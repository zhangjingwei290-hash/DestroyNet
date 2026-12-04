# SA5 V12 Cycle 4 冻结归档

[本轮变更与实测结果](RELEASE_NOTES.md) · [模型版本索引](../README.md)

归档日期 2026-11-10。部署由本目录的 `checkpoints/cycle_4.pt` 与上一冻结版本的 16 个对应方向专家共同组成。上一 GitHub 封版是 [SA5 V9](../sa5_v9_frozen_20261106/README.md)（`4178ca5`）。

| 入口 | 内容 |
|---|---|
| [架构](ARCHITECTURE.md) | 输入、共享控制器、破坏动作与修复 |
| [训练](TRAINING.md) | 采样设计、回报、PPO、训练量和停止条件 |
| [版本差异](CHANGES_FROM_V9.md) | 与仓库上一冻结版的逐项区别 |
| [实验结果](RESULTS.md) | 45×20 主实验、开发测试与诊断 |
| [工件与复现](ARTIFACTS.md) | 源码、权重、数据、结果格式和依赖路径 |

主实验按 Cai2026 表 3 时间预算完成 45 实例 × 20 搜索种子 × 3 方法，共 2,700 份，三方法共同参考总体 HV 为 V12 0.830512、ALNS 0.802115、VND 0.277075。见[最终报告](analysis/benchmark_45x20/REPORT.md)和[冻结声明](FREEZE_DECLARATION.json)。

正式机理消融在封存时仍在执行。归档保存其源码和已验收的 12 次技术冒烟，正式消融结果另行归档。
