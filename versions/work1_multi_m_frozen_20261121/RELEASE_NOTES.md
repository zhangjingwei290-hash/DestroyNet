# Work1 Cycle 8 · 同一权重跨目标数

**本轮工作**　相对 V12，将固定五维输入换成可变长目标 Token 集合。用 Set Attention 和 PMA 编码偏好，对 16 个冻结专家软融合。外层按 M=2/3/4/5 生成 100/91/120/126 个 Das–Dennis 参考方向，再由 MOEA/D-DRA 每批派发最多 16 个方向。

**实测结果**　官方跨维度验证选出 Cycle 8，同一权重完成 2–5 目标的 648 次开发期六方法测试。后来另行使用 Cai2026 预算完成 21,600 次正式运行，保持该锁定权重。正式全量结果采用各目标数独立参考前沿。

[架构与分解](ARCHITECTURE.md) · [训练与选权](TRAINING.md) · [相对 V12 的改动](CHANGES_FROM_V12.md) · [开发期结果](RESULTS.md) · [全量结果](../../experiments/solver-comparisons/work1-m2-m5-45iid-20seed)
