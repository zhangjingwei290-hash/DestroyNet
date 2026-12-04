# 模型版本与变更记录

先看版本记录了解本轮改动和实测证据，再进入该版的源码、权重与报告。模型封版和后续评测分开计次，同一权重新增结果时沿用原模型版本。

| 轮次 | 本轮主要改动 | 实测证据 | 入口 |
|---|---|---|---|
| V2 | 乘法 GRU 门控及方向适配，建立早期 PPO 对照 | 9 实例 × 20 种子，PPO 平均 HV 低于本轮启发式 | [版本记录](v2/RELEASE_NOTES.md) · [工件](v2/README.md) |
| V4 C | 偏好 FiLM、逐点采样、离散粒度与三阶段训练 | 9 × 5，本轮 PPO 在 HV 上 35 胜、10 负 | [版本记录](v4/RELEASE_NOTES.md) · [工件](v4/README.md) |
| V4.3 F | 连续 Beta 粒度、候选缓存和共享 CUDA Graph | 相同开发队列，平均 PPO 推理 13.85 → 1.70 ms | [版本记录](v4_3/RELEASE_NOTES.md) · [工件](v4_3/README.md) |
| V5 | 180 FIT 元训练，单元头服务 16 方向 | 45 × 20，本轮相对普通 ALNS 宏平均 HV 高 3.31%，IGD+ 低 19.88% | [版本记录](v5/RELEASE_NOTES.md) · [工件](v5/README.md) |
| V5 两步 Pilot | 方向适配、粒度输出与轨迹总收益目标 | 9 × 3，第二步共享元头的平均 IGD+ 最低，调参 ALNS 的平均 HV 最高 | [版本记录](v5_fix_pilot_20261030/RELEASE_NOTES.md) · [报告](v5_fix_pilot_20261030/README.md) |
| Step5 R2 | 方向适配、三模式结构化破坏与动态标量替换 | 45 × 20，三方法共同参考下 R2 的 HV 为 0.71941，ALNS-T 为 0.67936 | [版本记录](v5_step5_r2_frozen_20261102/RELEASE_NOTES.md) · [报告](v5_step5_r2_frozen_20261102/README.md) |
| SA5 V9 | 固定 16 专家，加入联合 PPO 训练的共享控制器 | 9 × 3，本轮三方比较总体 HV 0.87390，IGD+ 0.03475 | [版本记录](sa5_v9_frozen_20261106/RELEASE_NOTES.md) · [工件](sa5_v9_frozen_20261106/README.md) |
| SA5 V12 Cycle 4 | 七步局搜、按模式控制粒度、耦合修复、独立优化器 | 45 × 20，Cai2026 预算下相对 ALNS 的总体 HV 高 0.02840 | [版本记录](sa5_v12_frozen_20261110/RELEASE_NOTES.md) · [工件](sa5_v12_frozen_20261110/README.md) |
| **Work1 Cycle 8** | 可变长目标集合注意力、软专家融合、Das–Dennis 与 DRA | 同一权重跨 M=2–5，先完成 648 次开发期对照，再扩到 21,600 次全量对照 | [版本记录](work1_multi_m_frozen_20261121/RELEASE_NOTES.md) · [工件](work1_multi_m_frozen_20261121/README.md) |

[2026-12-04 全量评测归档的变更记录](comparison_results_frozen_20261204/RELEASE_NOTES.md)记载新增实验覆盖、补齐的旧结果和统计结论。[实验索引](../experiments/README.md)按研究问题定位报告。V3、V4.1、V4.2 的改动并入[早期演进记录](../docs/VERSION_CHANGES.md)。
