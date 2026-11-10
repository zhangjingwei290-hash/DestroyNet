# 结果与证据范围

## Cai2026 预算主实验

45 个真实实例、20 个搜索种子（20261104–20261123），三方法各 900 份。每个实例按 Cai2026 表 3 指定时间运行，预算 19–201 秒。81 份此前同协议结果经审计复用。初始种群配对，每个实例以三方法和全部种子建立共同经验参考前沿，逐种子计算 HV 和 IGD+ 后按实例等权汇总。

| 方法 | 总体 HV ↑ | 总体 IGD+ ↓ |
|---|---:|---:|
| V12 Cycle 4 | 0.830512 | 0.063641 |
| ALNS | 0.802115 | 0.080144 |
| VND | 0.277075 | 1.189937 |

[逐规模表](analysis/benchmark_45x20/macro.csv) · [逐实例表](analysis/benchmark_45x20/per_instance.csv) · [配对统计](analysis/benchmark_45x20/tests.csv) · [独立审计](analysis/benchmark_45x20/AUDIT.json)

## 开发测试和技术检查

- [9 实例×3 种子开发对照](analysis/development_9x3/REPORT.md)汇总 Cycle 4、末周期及四个历史方法。每套报告的归一化与参考前沿单独定义。
- [粒度诊断](analysis/development_9x3/GRAIN_BEHAVIOR.md)记录实际移除比例、规模、步次、停滞分组与修复器调用。
- [消融冒烟](evidence/ablations/SMOKE.json)覆盖三规模、四种方法、每次 5 秒，验证动作开关、共同初始种群、独立物理审计与报表生成。该批为技术检查。

[实际移除比例曲线](analysis/behavior_figures/01_adaptive_neighborhood.svg)来自 Cycle 4 开发测试。另有[固定状态下 16 偏好方向的模式概率](analysis/behavior_figures/04_all_16_preference_directions.svg)，使用训练期 1,008 状态、固定原方向专家输出，仅替换共享控制器的偏好输入，检验决策分布的响应。
