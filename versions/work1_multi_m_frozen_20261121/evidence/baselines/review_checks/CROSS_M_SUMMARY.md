# 跨目标维度汇总（合成数据离线报表校验）

每个 M 使用对应目标空间和共同参考前沿。

|M|方法|实例数|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|
|---:|---|---:|---:|---:|---:|---:|
|2|ours|3|0.110000|0.500000|0.100000|0.516667|
|2|dr_alns|3|0.270000|0.366667|0.240000|0.400000|
|2|single_dpr|3|0.350000|0.300000|0.300000|0.350000|
|2|alns|3|0.350000|0.300000|0.280000|0.366667|
|2|nsga3_alns|3|0.270000|0.366667|0.180000|0.450000|
|2|vnd|3|0.110000|0.500000|0.036667|0.600000|

|M|口径|对手|指标|Ours 胜/平/负|Holm-10 p|
|---:|---|---|---|---|---:|
|2|merged|dr_alns|hv|0/0/3|1|
|2|merged|dr_alns|igd_plus|0/0/3|1|
|2|merged|single_dpr|hv|0/0/3|1|
|2|merged|single_dpr|igd_plus|0/0/3|1|
|2|merged|alns|hv|0/0/3|1|
|2|merged|alns|igd_plus|0/0/3|1|
|2|merged|nsga3_alns|hv|0/0/3|1|
|2|merged|nsga3_alns|igd_plus|0/0/3|1|
|2|merged|vnd|hv|0/3/0|1|
|2|merged|vnd|igd_plus|0/3/0|1|
|2|mean_run|dr_alns|hv|0/0/3|1|
|2|mean_run|dr_alns|igd_plus|0/0/3|1|
|2|mean_run|single_dpr|hv|0/0/3|1|
|2|mean_run|single_dpr|igd_plus|0/0/3|1|
|2|mean_run|alns|hv|0/0/3|1|
|2|mean_run|alns|igd_plus|0/0/3|1|
|2|mean_run|nsga3_alns|hv|0/0/3|1|
|2|mean_run|nsga3_alns|igd_plus|0/0/3|1|
|2|mean_run|vnd|hv|3/0/0|1|
|2|mean_run|vnd|igd_plus|3/0/0|1|
