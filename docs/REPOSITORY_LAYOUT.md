# 仓库管理约定

## 目录分工

| 目录 | 存放内容 |
|---|---|
| [`versions/`](../versions/README.md) | 模型封版、架构、训练、权重、版本变更和复现实验入口 |
| [`experiments/`](../experiments/README.md) | 分目录存放求解器对比、消融与外部离线评估 |
| [`docs/`](.) | 跨版本说明、统计口径和仓库规范 |
| [`data/`](../data) | 共享输入数据 |
| [`dependencies/`](../dependencies) 与 [`third_party/`](../third_party) | 冻结依赖、上游材料和许可 |
| [`tools/`](../tools) | 归档、统计和核验工具 |
| [GitHub Releases](https://github.com/zhangjingwei290-hash/DestroyNet/releases) | 大体积原文件备份、清单与恢复说明 |

模型冻结包沿用已锁定路径，供源码、复现脚本和论文引用。独立评测按类别放入 `experiments/`，正式报告同时附模型冻结包入口。早期随模型发布的附带评测可在对应模型包和实验索引中找到。

## 新目录怎么命名

- 模型封版用 `<project>_<version>_<YYYYMMDD>`，如 `work1_cycle08_20261121`。名称里用实际部署版本，实验候选和最终选中权重在说明中列出。
- 新结果先选 `solver-comparisons/`、`ablations/` 或 `offline-comparisons/`。正式评测用 `<model>-<objective-scope>-<coverage>`，如 `work1-m2-m5-45iid-20seed`。协议记录日期与预算。若同一范围另跑一套预算，在目录名末尾加预算标识，清单记录模型提交与权重摘要。
- 文件名使用小写 ASCII。日期表示封版或发布日，配置记录实际起止时间、数据集、预算与种子。预算方案和统计口径写入实验说明与清单。

## 每轮需要记录什么

- `README.md` 提供源码、输入、权重、报告和原始结果的访问入口。
- `RELEASE_NOTES.md` 写清上一冻结版、本轮目标、实际改动、实测收益、退化项和未验证项。一个网络改动对应多个证据时，按试验范围分别列出。
- 实验目录保留 `PROTOCOL.md`、`REPORT.md` 和 `AUDIT.json`，注明方法、目标子集、数据与种子、逐例预算、硬件分配、指标参考前沿和校正后的显著性。工程优化另记时间、吞吐与验收条件。
- 源码、配置、权重、逐次档案和派生报告各自可定位。需要分卷时，Release 附文件清单、SHA-256 和恢复说明。

不同目标配置、预算、参考前沿或档案聚合方式分表呈现。只能在实验口径一致时报告同比提升。
