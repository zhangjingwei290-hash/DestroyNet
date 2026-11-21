# 文件索引

| 文件 | 用途 |
|---|---|
| PROTOCOL.md | 数据、网络、训练、验证与测试口径 |
| repo/network.py、repo/expert_features.py | 目标集合注意力、冻结专家与联合动作采样 |
| repo/action_rules.py、repo/session_contract.py | 粒度映射、破坏修复规则、七步 SA |
| repo/evaluate_case.py、repo/runner.py | 实例搜索、混合目标采样与子进程入口 |
| repo/dra.py、repo/objective_space.py、repo/solver/ | MOEA/D-DRA、激活目标和物理修复 |
| repo/training_pool.py、repo/gate_ppo.py、repo/convergence.py | 正交调度、滑动回放、PPO 和漂移判据 |
| repo/coordinator.py | 正式训练、验证选权与评测 |
| repo/reports.py、repo/statistics_base.py | 共同参考指标及配对检验 |
| repo/vnd_runtime.py、repo/vnd_moves.py、repo/vnd_unit.py | VND 及其四邻域验收 |
| repo/smoke.py、SMOKE.json | 第一阶段入口与验收记录 |
| smoke/analysis/CROSS_M_SUMMARY.md | 跨维度技术冒烟报表 |
