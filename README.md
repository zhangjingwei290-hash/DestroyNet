# 冻结神经破坏网络与 Work1 跨目标维度软专家网络

[完整对比实验归档（2026-12-04）](versions/comparison_results_frozen_20261204/README.md) 收录 Work1 的 21,600 次跨维度正式运行、R2 五目标四方法报告与 VND 档案，以及与 HEMT、DBMT 的离线对照。该入口也索引各版网络、训练源码及已有权重。

最新封版为 [Work1 目标集合注意力与软专家融合（2026-11-21）](versions/work1_multi_m_frozen_20261121/README.md)。同一 `cycle_8.pt` 权重完成 M=2、3、4、5 四种目标配置，使用 Das–Dennis 参考方向与 MOEA/D-DRA 搜索，分解子问题数分别为 100、91、120、126。发布内容包含网络与训练源码、全部候选权重、训练与验证记录、648 份六方法正式结果及统计审计。[架构与分解](versions/work1_multi_m_frozen_20261121/ARCHITECTURE.md) · [训练与选权](versions/work1_multi_m_frozen_20261121/TRAINING.md) · [结果](versions/work1_multi_m_frozen_20261121/RESULTS.md) · [工件与复现](versions/work1_multi_m_frozen_20261121/ARTIFACTS.md)。

归档日期：2026-10-29；V5两步Pilot追加日期：2026-10-30；Step5 r2追加日期：2026-11-02；SA5 V9追加日期：2026-11-06。该仓库存放V2、V4、V4.3、V5、两步Pilot、Step5 R2和SA5 V9的冻结源码、权重、训练配置及已完成实验数据。V3、V4.1、V4.2列入演进关系，没有在本仓库另立冻结权重版本。这里的网络是**破坏网络**；经典修复器与HEMT神经插入修复网络是不同组件。

| 目录 | 冻结对象 | 部署权重 |
|---|---|---|
| [V2](versions/v2/README.md) | 2026-10-23乘法GRU门控版，PPO与REINFORCE | 各最终元权重及16方向适配权重 |
| [V4](versions/v4/README.md) | Run C，全粒度分类动作 | 元权重及16方向适配权重 |
| [V4.3](versions/v4_3/README.md) | Run F，连续Beta粒度、CUDA Graph | 元权重及16方向适配权重 |
| [V5](versions/v5/README.md) | 三轮180合成FIT元训练、真实45例冻结评测 | 900次V5搜索实际使用的meta_complete.pt |
| [V5两步Pilot](versions/v5_fix_pilot_20261030/README.md) | 9真实实例×3seed；方向适配、q输出和轨迹总收益目标变更 | 第1步16方向；第2步共享meta与16方向 |
| [Step5 r2（最终45×20）](versions/v5_step5_r2_frozen_20261102/README.md) | 2026-11-02冻结，最新三方法比较各900次 | 实际选定r2共享meta及16方向，非r3 |
| [SA5 V9](versions/sa5_v9_frozen_20261106/README.md) | 六轮共享Controller联合PPO，validation45选模，9IID×3seed | 原R2 16专家＋第3轮868参数Controller |
| [SA5 V12](versions/sa5_v12_frozen_20261110/README.md) | 七步局搜、联合模式与粒度控制、45×20 正式评测 | 原 R2 的 16 专家＋V12 Cycle 4 |

V5两步Pilot的[机制与训练方式](versions/v5_fix_pilot_20261030/MECHANISMS.md)、[五方法逐seed结果](versions/v5_fix_pilot_20261030/step2_analysis/main_table.csv)、[完整三张表](versions/v5_fix_pilot_20261030/step2_analysis/REPORT.md)及[独立核验](versions/v5_fix_pilot_20261030/step2_analysis/VERIFICATION.json)已归档。调参ALNS与旧V5分别复用原45实例×20seed中的27份报告；本次新增搜索81次，总比较135份报告。调参ALNS和旧V5均未重跑。五方法本次共同参考尺度下的HV依次为0.814569、0.803593、0.781318、0.800145、0.793160；IGD+依次为0.082043、0.076046、0.080379、0.069689、0.073218。

- [网络架构与输入](docs/ARCHITECTURE.md)
- [训练方式与实测训练量](docs/TRAINING.md)
- [相对上一版的代码与配置改动](docs/VERSION_CHANGES.md)
- [已完成实验结果及统计口径](docs/RESULTS.md)
- [文件范围、路径与校验](docs/ARTIFACTS.md)

结果逐seed计算后汇总；历史V5主表为每实例20seed均值及样本SD，V5两步Pilot为每实例3seed均值及样本SD。不同数据集、预算或参考尺度分别呈现。Pilot五方法使用其共同经验参考，不与历史45×20表混用绝对值。

发布整理过程未执行新的训练、推理、搜索或重跑。归档源文件按字节复制；ARCHIVE_MANIFEST.json记录本地来源、大小和SHA256。历史配置中的绝对路径保留用于溯源，执行前需要在独立运行副本中重定位；原冻结配置不应直接覆盖。目录不是预先验证的跨平台容器。

上游DPR代码：[water-mirror/DPR](https://github.com/water-mirror/DPR)。原许可见[third_party/DPR_LICENSE](third_party/DPR_LICENSE)。本仓库中的五目标MOEA/D迁移与版本改动通过本仓库源码和文档列明。

## Step5 r2冻结（2026-11-02）

[完整入口](versions/v5_step5_r2_frozen_20261102/README.md)：整套r2共享meta和16方向权重、180FIT/45验证/45test输入、原r2及后续评测源码锁、2700份紧凑报告、最新三方法共同经验参考统计及逐实例论文表。MOEA/D–ALNS、MOEA/D–ALNS-T、MOEA/D–DPR总体经验HV分别0.64350326/0.67935885/0.71940902，IGD+分别0.14801332/0.12803591/0.10095978；20seed为搜索重复。原四/六方法参考报告单独保留，不能混用绝对值。发布前文件/统计核验不加载模型、不执行新训练/搜索。

## SA5 V9 冻结（2026-11-06）

[版本入口](versions/sa5_v9_frozen_20261106/README.md) · [架构](versions/sa5_v9_frozen_20261106/ARCHITECTURE.md) · [训练](versions/sa5_v9_frozen_20261106/TRAINING.md) · [与上一GitHub R2差异](versions/sa5_v9_frozen_20261106/CHANGES_FROM_R2.md) · [探测实验清单](versions/sa5_v9_frozen_20261106/DIAGNOSTICS.md) · [结果与口径](versions/sa5_v9_frozen_20261106/RESULTS.md)。

V9加载原R2全部16个对应方向专家并冻结，新增22维输入、三项模式偏移＋一项Beta中心logit偏移的868参数共享Controller。fit180池实际抽18IID，名义54分钟采样，6轮/12个PPO优化步，181360条优化动作；validation45比较第3/6轮共90次运行，选第3轮。每会话最多五步SA，GPU首步批编码、CPU NumPy轻头、16修复进程同步执行。

9开发IID×3seed主表采用roulette、V8 NumPy和V9共同经验参考、逐seed独立评分。三者总体HV分别0.8427661252/0.8508122903/0.8739028170，IGD+分别0.0537265755/0.0451862889/0.0347458662。与旧R2、原生DBMT的两套历史离线比较另列参考与seed/硬件差异。训练、验证、测试、技术检查及历史探测的范围分别记录；本次归档没有新增求解运行。


## SA5 V12 冻结（2026-11-10）

[版本入口](versions/sa5_v12_frozen_20261110/README.md) · [架构](versions/sa5_v12_frozen_20261110/ARCHITECTURE.md) · [训练](versions/sa5_v12_frozen_20261110/TRAINING.md) · [与 V9 差异](versions/sa5_v12_frozen_20261110/CHANGES_FROM_V9.md) · [主实验报告](versions/sa5_v12_frozen_20261110/analysis/benchmark_45x20/REPORT.md)。

封存 V12 Cycle 4、12 周期训练记录及检查点、主实验 2,700 份紧凑结果和统计审计、开发诊断以及 12 次机理消融冒烟。按 Cai2026 预算得到的三方法共同参考总体 HV 分别为 V12 0.830512、ALNS 0.802115、VND 0.277075。
