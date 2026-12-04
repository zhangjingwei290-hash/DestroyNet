# 最新全量比较：vnd

各方法45实例×20搜索seed；本表累计档案与单seed指标分开。采用本次方法集合的共同经验前沿，不直接混用旧参考数值。

|方法|累计档案HV↑|累计档案IGD+↓|单seed HV均值|单seed IGD+均值|
|---|---:|---:|---:|---:|
|MOEA/D–ALNS|0.84649980|0.06636085|0.67143499|0.15110541|
|MOEA/D–ALNS-T|0.88056784|0.05259088|0.70901224|0.13026280|
|MOEA/D–DPR|0.90792300|0.02856383|0.74199538|0.10983725|
|MOEA/D–VND|0.49958420|0.51628852|0.34159076|0.81492478|

|口径|本文方法对比|指标|胜/平/负|R+|R−|原始p|Holm p|
|---|---|---|---|---:|---:|---:|---:|
|pooled|MOEA/D–ALNS|hv|31/0/14|811.0|224.0|0.00065387586|0.0019616276|
|pooled|MOEA/D–ALNS|igd_plus|33/0/12|861.0|174.0|4.8461233e-05|0.00019384493|
|pooled|MOEA/D–ALNS-T|hv|27/0/18|643.0|392.0|0.159694|0.159694|
|pooled|MOEA/D–ALNS-T|igd_plus|27/0/18|737.0|298.0|0.012437501|0.024875002|
|pooled|MOEA/D–VND|hv|43/0/2|1013.0|22.0|3.0468073e-11|1.8280844e-10|
|pooled|MOEA/D–VND|igd_plus|41/0/4|990.0|45.0|9.5820951e-10|4.7910476e-09|
|own_seed_mean|MOEA/D–ALNS|hv|38/0/7|909.0|126.0|2.1246003e-06|8.498401e-06|
|own_seed_mean|MOEA/D–ALNS|igd_plus|36/0/9|885.0|150.0|1.1105066e-05|3.3315197e-05|
|own_seed_mean|MOEA/D–ALNS-T|hv|28/0/17|694.0|341.0|0.046247481|0.055106837|
|own_seed_mean|MOEA/D–ALNS-T|igd_plus|31/0/14|712.0|323.0|0.027553419|0.055106837|
|own_seed_mean|MOEA/D–VND|hv|42/0/3|1016.0|19.0|1.745093e-11|1.0470558e-10|
|own_seed_mean|MOEA/D–VND|igd_plus|41/0/4|993.0|42.0|6.4704864e-10|3.2352432e-09|

逐实例20seed均值/样本SD见main_table.csv；累计档案逐IID见pooled_per_instance.csv。

- same desktop, later host-load epoch than R2
- old outer fixed physical scalar and pymoo replacement differs from R2 dynamic scalar/gainTop2
- random q uses exact same original ALNS-T support/update; only conditional q-selection rule changes
- one R2 training seed,20 searchseeds;45 instances inspected,12 used selection;not blind/OOD

工程事件：VND第二seed搜索已完成后，审计中浮点运算顺序与原搜索不同而停止。审计改为与原搜索一致的先归一化后乘权重；全部既有90次搜索重新审计后复用，未修改搜索接受规则、原始结果或预算。证据及有效源码锁见ENGINEERING_AMENDMENT.json。