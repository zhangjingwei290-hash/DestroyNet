# M=5 六方法对照

激活目标索引 (0, 1, 2, 3, 4)。每个 IID 使用参评方法全部种子的共同经验前沿。配对检验以 IID 为单位。每种统计口径独立计算每个对手的 Holm-2 和 Ours 对全部对手的 Holm-10。单次标准差为样本标准差，单种子时留空。

|方法|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|平均批次|平均尝试|
|---|---:|---:|---:|---:|---:|---:|
|ours|0.471398|0.156648|0.471398|0.156648|4.00|368.00|
|dr_alns|0.535645|0.149645|0.535645|0.149645|4.00|389.33|
|single_dpr|0.453815|0.190300|0.453815|0.190300|4.00|378.67|
|alns|0.561824|0.116647|0.561824|0.116647|2.67|261.33|
|nsga3_alns|0.571326|0.100357|0.571326|0.100357|2.67|234.67|
|vnd|0.076704|1.785560|0.076704|1.785560|11.33|23928.33|

|口径|左方法|右方法|指标|左方胜/平/负|exact p|Holm-2 p|Holm-10 p|
|---|---|---|---|---|---:|---:|---:|
|merged|ours|dr_alns|hv|1/0/2|0.75|1|1|
|merged|ours|dr_alns|igd_plus|1/0/2|0.75|1|1|
|merged|ours|single_dpr|hv|2/0/1|0.75|1|1|
|merged|ours|single_dpr|igd_plus|2/0/1|0.5|1|1|
|merged|ours|alns|hv|1/0/2|0.5|1|1|
|merged|ours|alns|igd_plus|1/0/2|0.5|1|1|
|merged|ours|nsga3_alns|hv|1/0/2|0.5|1|1|
|merged|ours|nsga3_alns|igd_plus|1/0/2|0.5|1|1|
|merged|ours|vnd|hv|3/0/0|0.25|0.5|1|
|merged|ours|vnd|igd_plus|3/0/0|0.25|0.5|1|
|mean_run|ours|dr_alns|hv|1/0/2|0.75|1|1|
|mean_run|ours|dr_alns|igd_plus|1/0/2|0.75|1|1|
|mean_run|ours|single_dpr|hv|2/0/1|0.75|1|1|
|mean_run|ours|single_dpr|igd_plus|2/0/1|0.5|1|1|
|mean_run|ours|alns|hv|1/0/2|0.5|1|1|
|mean_run|ours|alns|igd_plus|1/0/2|0.5|1|1|
|mean_run|ours|nsga3_alns|hv|1/0/2|0.5|1|1|
|mean_run|ours|nsga3_alns|igd_plus|1/0/2|0.5|1|1|
|mean_run|ours|vnd|hv|3/0/0|0.25|0.5|1|
|mean_run|ours|vnd|igd_plus|3/0/0|0.25|0.5|1|

逐实例、种子及步数统计见同目录 CSV。
