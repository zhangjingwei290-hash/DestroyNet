# 全45IID与20seed扩展

复制已完成Cai9实验repo。搜索入口、网络、修复、接受、预算计时、审计及指标函数逐字保留。改动限于新plan、独立协调器、已完成81份只读复用、互不重叠的CPU双路调度及吞吐校准；runner的b路CPU岛映射改为parent14/15、workers0–5，a路保持原版。monitor覆盖a/b/single。45个表3预算与20个固定seed预声明于plan。正式2700份、复用81份，其余2619份。
