# 训练、停止和唯一权重选择

Work1 从冻结专家出发训练顶层 ObjectiveSetController 和独立 Critic。三种规模各周期使用一个 fit 实例，每例 180 秒，每周期采样预算 540 秒。每批循环 M=2、3、4、5，每个目标维度维护独立搜索状态，发现的合法解投影到各自档案。按真实动作采样时间标记早、中、晚三阶段。前 12 周期各规模按结构格轮换，共使用 36 个不同 fit 实例。

回放池保留最近四个周期，按结构格、目标维度和阶段均衡抽样。回报使用质量改进及墙钟机会成本，联合对数似然覆盖模式、Beta 粒度和选点或路线前缀。Critic 回报按规模、目标数、阶段分层标准化，优势在规模与阶段桶内标准化。Actor 最大三轮更新，周期起点近似 KL 超过 0.015 时回滚该轮；历史重要性比率限制于 [0.25,4]，PPO 裁剪区间 [0.8,1.2]。Actor 学习率由 0.002 余弦下降到 0.0002，独立 Critic 学习率为 0.003。

参考面板为第一个周期采集的 288 个训练状态，覆盖三个规模、四个 M 和三个阶段。从周期 8 起检查连续两周期粒度与模式平均绝对漂移均小于 0.006，并检查当前 Critic EV。实际训练跑满 12 周期，累计计划采样 6,480 秒，停止原因为 `max_cycles_without_convergence`。周期 12 的 delta_u 为 0.0028372235692947756，delta_mode 为 0.012140582799136653，Critic EV 为 0.5104037523269653。

保存周期 4、6、8、10、12 及逐周期 behavior 权重。用官方独立 validation 数据中固定的 9 个分层实例，在四种 M 下对各候选每例搜索 30 秒。综合 HV 和 IGD+ 排名，选中 `cycle_8.pt`。该权重 SHA256 为 `5cb073c55f00ed03c2260cc8b8898511720e647c0fcd4e92f83d780e6a2bd1cc`，随后四个 M 的正式 Ours 测试均固定使用此权重。

逐周期记录见 [training_history.json](evidence/work1/training_history.json)，选权记录见 [SELECTED_CHECKPOINT.json](evidence/work1/SELECTED_CHECKPOINT.json)，完整选权分析见 [TRAINING_CONVERGENCE_AND_VALIDATION.md](evidence/work1/TRAINING_CONVERGENCE_AND_VALIDATION.md)。技术 smoke 及其局部 PPO 检查单独保存在 evidence 和 results 的 smoke 分组。

DR-ALNS-adapted 基线独立训练 12 个周期，使用离散破坏类型、十档粒度与直接修复算子选择。它通过同一验证面板选中周期 12。训练采样以 180 秒为常规窗口，窗口内已发起批次执行完七步，缺少的 M×阶段完整会话按协议补采，补采的实际状态与时间特征保留。验证和正式测试沿用严格墙钟预算。对应源码、训练历史和选权凭证保存在 baselines 分组。
