# 仓库管理约定

## 目录分工

| 目录 | 存放内容 |
|---|---|
| [`versions/`](../versions/README.md) | 模型封版、架构、训练、权重、版本变更和复现实验入口 |
| [`experiments/`](../experiments/README.md) | 按求解器对比、消融、外部离线对照查找结果 |
| [`docs/`](.) | 跨版本说明、统计口径和仓库规范 |
| [`data/`](../data) | 共享输入数据 |
| [`dependencies/`](../dependencies) 与 [`third_party/`](../third_party) | 冻结依赖、上游材料和许可 |
| [`tools/`](../tools) | 归档、统计和核验工具 |
| [GitHub Releases](https://github.com/zhangjingwei290-hash/DestroyNet/releases) | 大体积原文件备份、清单与恢复说明 |

当前目录名是历史锁定路径。已有封版继续沿用原路径，方便源码、复现脚本和论文链接定位。

## 新目录怎么命名

- 模型封版用 `<project>_<version>_<YYYYMMDD>`，如 `work1_cycle08_20261121`。名称里用实际部署版本，实验候选和最终选中权重在说明中列出。
- 新结果用 `<study>_<objective-scope>_<coverage>_<YYYYMMDD>`，如 `solver-comparison_m02-m05_45iid-20seed_20261204`。同一锁定模型增加数据时，新建实验目录并记录模型提交与权重摘要。
- 文件名使用小写 ASCII。日期表示封版或发布日，配置记录实际起止时间、数据集、预算与种子。预算方案和统计口径写入实验说明与清单。

## 每轮需要记录什么

- `README.md` 提供源码、输入、权重、报告和原始结果的访问入口。
- `RELEASE_NOTES.md` 写清上一冻结版、本轮目标、实际改动、实测收益、退化项和未验证项。一个网络改动对应多个证据时，按试验范围分别列出。
- 实验目录保留 `PROTOCOL.md`、`REPORT.md` 和 `AUDIT.json`，注明方法、目标子集、数据与种子、逐例预算、硬件分配、指标参考前沿和校正后的显著性。工程优化另记时间、吞吐与验收条件。
- 源码、配置、权重、逐次档案和派生报告各自可定位。需要分卷时，Release 附文件清单、SHA-256 和恢复说明。

不同目标配置、预算、参考前沿或档案聚合方式分表呈现。只能在实验口径一致时报告同比提升。
