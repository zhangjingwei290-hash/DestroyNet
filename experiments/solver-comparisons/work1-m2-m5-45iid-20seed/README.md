# Work1 跨目标数六方法对比

固定 Work1 Cycle 8，2–5 目标各跑 **45 实例 × 20 种子 × 6 方法**。使用 Cai2026 表 3 的逐实例预算（19–201 秒）。每个目标数独立构建共同参考前沿。

| 目标数 | 完整目录 | 统计报告 | 逐次档案 |
|---|---|---|---|
| 2 | [m2](m2) | [报告](m2/analysis/REPORT.md) | [数据](m2/results) |
| 3 | [m3](m3) | [报告](m3/analysis/REPORT.md) | [数据](m3/results) |
| 4 | [m4](m4) | [报告](m4/analysis/REPORT.md) | [数据](m4/results) |
| 5 | [m5](m5) | [报告](m5/analysis/REPORT.md) | [数据](m5/results) |

[总表](REPORT.md) · [本轮结果记录](../../RELEASE_NOTES.md) · [评测源码](source/repo) · [协议与并行配额](evidence/PROTOCOL.md) · [完成凭证](evidence/COMPLETE.json)

[Work1 网络、训练和 Cycle 8](../../../versions/work1_multi_m_frozen_20261121/README.md) · [冻结专家与物理实现](../../../versions/v5_step5_r2_frozen_20261102/README.md)

结果以 gzip JSONL 按实例分片，每行含源文件相对路径、原文件 SHA-256 和结果对象，可用 Python 的 `gzip.open(..., "rt", encoding="utf-8")` 逐行读取。[原始目录备份](https://github.com/zhangjingwei290-hash/DestroyNet/releases/tag/dpr-raw-backup-20261204)
