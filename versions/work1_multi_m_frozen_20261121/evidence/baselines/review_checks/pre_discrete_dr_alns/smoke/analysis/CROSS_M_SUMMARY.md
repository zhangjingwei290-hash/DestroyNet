# 跨目标维度汇总（5 秒技术冒烟）

每个 M 使用对应目标空间和共同参考前沿。

|M|方法|实例数|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|
|---:|---|---:|---:|---:|---:|---:|
|2|ours|3|0.475249|0.247099|0.475249|0.247099|
|2|dr_alns|3|0.667178|0.089235|0.667178|0.089235|
|2|single_dpr|3|0.496733|0.217807|0.496733|0.217807|
|2|alns|3|0.485397|1.383249|0.485397|1.383249|
|2|nsga3_alns|3|0.564996|0.120593|0.564996|0.120593|
|2|vnd|3|0.095795|1.979837|0.095795|1.979837|
|5|ours|3|0.471398|0.156648|0.471398|0.156648|
|5|dr_alns|3|0.535645|0.149645|0.535645|0.149645|
|5|single_dpr|3|0.453815|0.190300|0.453815|0.190300|
|5|alns|3|0.561824|0.116647|0.561824|0.116647|
|5|nsga3_alns|3|0.571326|0.100357|0.571326|0.100357|
|5|vnd|3|0.076704|1.785560|0.076704|1.785560|

|M|口径|对手|指标|Ours 胜/平/负|Holm-10 p|
|---:|---|---|---|---|---:|
|2|merged|dr_alns|hv|1/0/2|1|
|2|merged|dr_alns|igd_plus|1/0/2|1|
|2|merged|single_dpr|hv|2/0/1|1|
|2|merged|single_dpr|igd_plus|2/0/1|1|
|2|merged|alns|hv|2/0/1|1|
|2|merged|alns|igd_plus|2/0/1|1|
|2|merged|nsga3_alns|hv|1/0/2|1|
|2|merged|nsga3_alns|igd_plus|1/0/2|1|
|2|merged|vnd|hv|3/0/0|1|
|2|merged|vnd|igd_plus|3/0/0|1|
|2|mean_run|dr_alns|hv|1/0/2|1|
|2|mean_run|dr_alns|igd_plus|1/0/2|1|
|2|mean_run|single_dpr|hv|2/0/1|1|
|2|mean_run|single_dpr|igd_plus|2/0/1|1|
|2|mean_run|alns|hv|2/0/1|1|
|2|mean_run|alns|igd_plus|2/0/1|1|
|2|mean_run|nsga3_alns|hv|1/0/2|1|
|2|mean_run|nsga3_alns|igd_plus|1/0/2|1|
|2|mean_run|vnd|hv|3/0/0|1|
|2|mean_run|vnd|igd_plus|3/0/0|1|
|5|merged|dr_alns|hv|1/0/2|1|
|5|merged|dr_alns|igd_plus|1/0/2|1|
|5|merged|single_dpr|hv|2/0/1|1|
|5|merged|single_dpr|igd_plus|2/0/1|1|
|5|merged|alns|hv|1/0/2|1|
|5|merged|alns|igd_plus|1/0/2|1|
|5|merged|nsga3_alns|hv|1/0/2|1|
|5|merged|nsga3_alns|igd_plus|1/0/2|1|
|5|merged|vnd|hv|3/0/0|1|
|5|merged|vnd|igd_plus|3/0/0|1|
|5|mean_run|dr_alns|hv|1/0/2|1|
|5|mean_run|dr_alns|igd_plus|1/0/2|1|
|5|mean_run|single_dpr|hv|2/0/1|1|
|5|mean_run|single_dpr|igd_plus|2/0/1|1|
|5|mean_run|alns|hv|1/0/2|1|
|5|mean_run|alns|igd_plus|1/0/2|1|
|5|mean_run|nsga3_alns|hv|1/0/2|1|
|5|mean_run|nsga3_alns|igd_plus|1/0/2|1|
|5|mean_run|vnd|hv|3/0/0|1|
|5|mean_run|vnd|igd_plus|3/0/0|1|
