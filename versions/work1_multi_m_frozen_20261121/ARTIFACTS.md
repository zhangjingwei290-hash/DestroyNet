# 工件范围与复现

| 路径 | 内容 |
|---|---|
| `source/sa5_work1_soft_expert_multi_m_20261114/repo/` | 原字节 Work1 网络、训练、选权、搜索、报表和 smoke 源码 |
| `source/sa5_work1_full_baselines_multi_m_20261115/repo/` | 六方法基线、增量结果复用、训练与统计源码 |
| `checkpoints/work1/` | 所有 17 份 behavior 和周期检查点，正式部署为 cycle_8.pt |
| `checkpoints/baselines/` | DR-ALNS-adapted 的 17 份检查点，正式部署为 cycle_12.pt |
| `results/` | 正式测试648份、候选验证360份、训练搜索72份、技术smoke38份的紧凑结果 |
| `training/` | 两组固定参考面板、72场训练动作记录、原始张量轨迹本地索引 |
| `analysis/` | 三方法及六方法原始报告、表格、经验参考前沿和审计 |
| `evidence/` | 协议、训练历史、选权、完成凭证、源码来源和CASE配对记录 |
| `data/INPUT_ROLES.json` | 本仓库共享数据位置、45例预算、9例测试面板和种子 |

每份紧凑结果保留完整最终路线与五目标、完整初始种群、参考方向、预算、逐方向统计、批次记录、物理审计状态、分步粒度统计及原文件 SHA256。逐动作 `records` 与 VND 逐会话 `vnd_sessions` 在正式测试紧凑结果中保存原始条数，训练动作 records 单独以 JSONL gzip 发布。固定参考面板以原始 PyTorch 文件的 gzip 字节副本发布。

完整图特征与回放张量轨迹在实验机保留，来源、大小及 SHA256 见 `training/LOCAL_ROLLOUT_INDEX.json`。本目录包含已保存的网络参数、训练算法、动作与收益转移记录、训练历史和选权记录。精确恢复历史优化器状态需要原运行保存对应优化器状态；本次原训练入口按周期保存 actor 参数。

## 共享依赖

16 个专家位于同仓库 `versions/v5_step5_r2_frozen_20261102/checkpoints/direction_00.pt` 至 `direction_15.pt`。共享物理模型、修复器与 MOEA/D 路线算子位于该版本的 `physical/` 和 `evaluation_source/`；fit180、validation45、test45 位于其 `data/`。这些文件由前序封版提供，本版本冻结声明逐项绑定专家 SHA256。

归档环境版本记录在 `evidence/ARCHIVE_ENVIRONMENT.json`。原实现使用 CUDA PyTorch、pymoo、moocore、NumPy、SciPy 和 psutil，Windows 进程池的 CPU 亲和配置保留在源码中。原路径和硬件配额用于实验溯源，移机执行须在独立工作副本中重定位 F、实验根和 CPU 配额。

## 使用顺序

1. 克隆整个仓库，以获得共享数据、物理实现和专家权重。
2. 从仓库根执行 `python -B tools/verify_work1_archive.py`，校验封存文件和历史指标。
3. 查看 README 的目标配置，并在独立工作副本中配置实际路径和 CUDA 环境。
4. Work1 源实验入口为 `repo/smoke.py` 和 `repo/coordinator.py --formal-confirmed`，六方法源实验使用对应 baselines 源码目录中的同名入口。正式入口包含训练与搜索，应根据目的选择入口。
5. 读取紧凑结果时用 `gzip.open(..., 'rt', encoding='utf-8')` 逐行 `json.loads`，每行的 `result` 是对应方法结果。重新生成六方法报表时可直接使用归档结果中的 `step_totals`、`batch_count` 和 `attempt_count`。

`PACKAGE_CONTENTS.json` 列出本版本所有工件的大小与 SHA256，`VERIFICATION.json` 记录封版校验结果。源码按原字节保留，发布说明与结果在本版本独立维护。
