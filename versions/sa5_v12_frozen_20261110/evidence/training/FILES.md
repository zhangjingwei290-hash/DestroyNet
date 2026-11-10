# 文件

- coordinator.py：仅在冒烟通过后启动连续训练、54次测试和六方法报告；claim防止重复启动。
- plan.json、PROTOCOL.md：授权配置和实现契约。
- repo/smoke.py：3/3/8秒在线冒烟及合成优化核验，不启动正式队列。
- repo/gate_ppo.py：独立优化器与均衡PPO。
- repo/reports.py：六方法共同参考统计、Holm30及审计。
- repo/grain_diagnosis.py：测试行为统计。
- SMOKE.json：当前升级版技术检查与完整会话覆盖。
- SOURCE_MANIFEST.json：运行源码锁。
- TRAIN_SELECTION.json、ref_panel.pt、training_history.json、TRAINING_COMPLETE.json：训练实例、固定状态面板、各周期记录与停止原因。
- checkpoints/：零输出初始权重、各周期Gate和优化器状态、中期和最终权重。
- v12_conv_completed.json、v12_c4_completed.json：各27条测试结果。
- analysis/：六方法报告、完整指标与配对统计及粒度行为。
- COMPLETE.json或FAILURE.json：完成或异常标记。
