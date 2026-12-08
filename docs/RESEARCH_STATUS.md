# 当前研究状态

2026-12-09 · OmniRe原配置25K恢复至40K，25K横移测试已并行完成。

任务 `OMNIRE-LATERAL25-20261209`。原配置、学习率和原生采样日历下，25K完整状态从25001继续到40000。最近核验step 36168，主训练PID 22862，恢复控制器PID22854。完整30K检查点已落盘，原进程25K之后至29,343步的4,343次未落盘更新作为重放记账。

198个25K横移图、66份前视浮点场、18张拟合机位图和三路原生入口冷复核完成。散点暗斑减少、车辆原位更清楚，±1m仍见侧缘拖影，±2m分层更明显；按原计划继续40K复核。图像与字段重组66项像素差0，共用道路支撑P90的独立归约差0，Chrome1440/780/375通过。

[横移入口与组件图](../research/omnire_lateral25_20261209/README.md) · [并行容量](autoresearch/omnire_lateral25_20261209/parallel_capacity_passed.json) · [恢复记录](autoresearch/omnire_lateral25_20261209/resume_preflight.json)。原始字段已取回，GPU继续开机；根任务40K后的GPU评价队列继续，未执行电源动作。failure_ledger_delta:none；human_verdict:null。
