# 跨目标维度汇总（正式测试）

每个 M 使用对应目标空间和共同参考前沿。

|M|方法|实例数|合并 HV ↑|合并 IGD+ ↓|单次 HV 均值|单次 IGD+ 均值|
|---:|---|---:|---:|---:|---:|---:|
|5|ours|9|0.901816|0.028985|0.851868|0.050741|
|5|dr_alns|9|0.937617|0.013245|0.888097|0.034766|
|5|single_dpr|9|0.890681|0.033411|0.852911|0.049768|
|5|alns|9|0.898253|0.038669|0.844070|0.060901|
|5|nsga3_alns|9|0.800641|0.083302|0.740960|0.115573|
|5|vnd|9|0.464706|0.685264|0.419490|0.786401|
|2|ours|9|0.817131|0.024207|0.786183|0.046220|
|2|dr_alns|9|0.821971|0.016459|0.770818|0.051060|
|2|single_dpr|9|0.822949|0.022024|0.777588|0.051272|
|2|alns|9|0.718934|0.119225|0.683893|0.160352|
|2|nsga3_alns|9|0.638392|0.207387|0.610039|0.229134|
|2|vnd|9|0.419997|1.708271|0.393057|1.807511|

|M|口径|对手|指标|Ours 胜/平/负|Holm-10 p|
|---:|---|---|---|---|---:|
|5|merged|dr_alns|hv|3/0/6|0.37109|
|5|merged|dr_alns|igd_plus|2/0/7|0.23438|
|5|merged|single_dpr|hv|2/0/7|1|
|5|merged|single_dpr|igd_plus|4/0/5|1|
|5|merged|alns|hv|6/0/3|1|
|5|merged|alns|igd_plus|7/0/2|0.51562|
|5|merged|nsga3_alns|hv|8/0/1|0.070312|
|5|merged|nsga3_alns|igd_plus|8/0/1|0.070312|
|5|merged|vnd|hv|9/0/0|0.039062|
|5|merged|vnd|igd_plus|8/0/1|0.070312|
|5|mean_run|dr_alns|hv|3/0/6|0.39062|
|5|mean_run|dr_alns|igd_plus|2/0/7|0.32812|
|5|mean_run|single_dpr|hv|2/0/7|1|
|5|mean_run|single_dpr|igd_plus|3/0/6|1|
|5|mean_run|alns|hv|6/0/3|1|
|5|mean_run|alns|igd_plus|7/0/2|0.37109|
|5|mean_run|nsga3_alns|hv|9/0/0|0.039062|
|5|mean_run|nsga3_alns|igd_plus|9/0/0|0.039062|
|5|mean_run|vnd|hv|9/0/0|0.039062|
|5|mean_run|vnd|igd_plus|9/0/0|0.039062|
|2|merged|dr_alns|hv|3/1/5|1|
|2|merged|dr_alns|igd_plus|3/1/5|1|
|2|merged|single_dpr|hv|5/1/3|1|
|2|merged|single_dpr|igd_plus|5/1/3|1|
|2|merged|alns|hv|8/1/0|0.078125|
|2|merged|alns|igd_plus|8/1/0|0.078125|
|2|merged|nsga3_alns|hv|8/1/0|0.078125|
|2|merged|nsga3_alns|igd_plus|8/1/0|0.078125|
|2|merged|vnd|hv|8/1/0|0.078125|
|2|merged|vnd|igd_plus|8/1/0|0.078125|
|2|mean_run|dr_alns|hv|6/1/2|1|
|2|mean_run|dr_alns|igd_plus|4/1/4|1|
|2|mean_run|single_dpr|hv|4/1/4|1|
|2|mean_run|single_dpr|igd_plus|4/1/4|1|
|2|mean_run|alns|hv|8/1/0|0.078125|
|2|mean_run|alns|igd_plus|8/1/0|0.078125|
|2|mean_run|nsga3_alns|hv|8/1/0|0.078125|
|2|mean_run|nsga3_alns|igd_plus|8/1/0|0.078125|
|2|mean_run|vnd|hv|8/1/0|0.078125|
|2|mean_run|vnd|igd_plus|8/1/0|0.078125|
