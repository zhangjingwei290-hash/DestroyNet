# V12 训练

从冻结 fit180 池按规模各无放回抽 12 例。每周期三个规模各采集 180 秒，按规模、搜索阶段、方向做平衡联合更新。训练完成 12 个周期，名义有效采样 6,480 秒，记录 393,568 条训练动作。收敛监测在固定的 1,008 状态面板上计算平均粒度参数与模式概率漂移。本次达到 12 周期上限，未满足连续两周期的稳定阈值。

只使用完整七步会话的训练样本。即时回报包括标量改进、历史突破奖励与以 EMA 估计的时间机会成本，回报按接受事件门控并以 γ=0.6 递推。Critic 独立 Adam、10 epoch。Gate 独立 Adam，学习率 0.0025 至 0.0008 余弦衰减，PPO 每周期最多 6 epoch、微批 512、clip 区间 0.8–1.2，联合模式和条件 Beta 似然，熵系数 0.001。近似 KL 超过 0.035 时结束当周期的剩余 PPO epoch。

本轮跳过 validation45。开发测试比较 cycle_4 与末周期权重，各 9 实例 × 3 种子。后续 45×20 主实验加载 cycle_4。保留初始、各周期、末周期及训练恢复检查点。

[采样计划](evidence/training/TRAIN_SELECTION.json) · [逐周期记录](evidence/training/training_history.json) · [训练结束记录](evidence/training/TRAINING_COMPLETE.json) · [PPO 实现](source/training/repo/gate_ppo.py) · [回报实现](source/training/repo/opportunity.py)
