# M=2 六方法对照

激活目标索引 (1, 2)。每个 IID 使用参评方法全部种子的共同经验前沿。配对检验以 IID 为单位。每种统计口径独立计算每个对手的 Holm-2 和 Ours 对全部对手的 Holm-10。单次标准差为样本标准差，单种子时留空。

|方法|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|平均批次|平均尝试|
|---|---:|---:|---:|---:|---:|---:|
|ours|0.475249|0.247099|0.475249|0.247099|4.00|362.67|
|dr_alns|0.667178|0.089235|0.667178|0.089235|4.00|394.67|
|single_dpr|0.496733|0.217807|0.496733|0.217807|4.00|384.00|
|alns|0.485397|1.383249|0.485397|1.383249|2.67|245.33|
|nsga3_alns|0.564996|0.120593|0.564996|0.120593|2.33|240.00|
|vnd|0.095795|1.979837|0.095795|1.979837|11.67|22007.00|

|口径|左方法|右方法|指标|左方胜/平/负|exact p|Holm-2 p|Holm-10 p|
|---|---|---|---|---|---:|---:|---:|
|merged|ours|dr_alns|hv|1/0/2|0.75|1|1|
|merged|ours|dr_alns|igd_plus|1/0/2|0.75|1|1|
|merged|ours|single_dpr|hv|2/0/1|1|1|1|
|merged|ours|single_dpr|igd_plus|2/0/1|1|1|1|
|merged|ours|alns|hv|2/0/1|1|1|1|
|merged|ours|alns|igd_plus|2/0/1|0.75|1|1|
|merged|ours|nsga3_alns|hv|1/0/2|0.75|1|1|
|merged|ours|nsga3_alns|igd_plus|1/0/2|0.75|1|1|
|merged|ours|vnd|hv|3/0/0|0.25|0.5|1|
|merged|ours|vnd|igd_plus|3/0/0|0.25|0.5|1|
|mean_run|ours|dr_alns|hv|1/0/2|0.75|1|1|
|mean_run|ours|dr_alns|igd_plus|1/0/2|0.75|1|1|
|mean_run|ours|single_dpr|hv|2/0/1|1|1|1|
|mean_run|ours|single_dpr|igd_plus|2/0/1|1|1|1|
|mean_run|ours|alns|hv|2/0/1|1|1|1|
|mean_run|ours|alns|igd_plus|2/0/1|0.75|1|1|
|mean_run|ours|nsga3_alns|hv|1/0/2|0.75|1|1|
|mean_run|ours|nsga3_alns|igd_plus|1/0/2|0.75|1|1|
|mean_run|ours|vnd|hv|3/0/0|0.25|0.5|1|
|mean_run|ours|vnd|igd_plus|3/0/0|0.25|0.5|1|

逐实例、种子及步数统计见同目录 CSV。
