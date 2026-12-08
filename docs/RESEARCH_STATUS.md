# 当前研究状态

2026-12-08 · 正式5K及378同位姿渲染完成，精确接续官方40K中。

唯一任务 `OMNIRE-SCENE065-GPU-20261208`，用户要求直接进行GPU实验并保持远端开机。实际RTX4080 SUPER UUID `GPU-c53e61af-abd6-af9f-0c48-2bfbe5bd6b10`，SSH可达；原生CUDA KNN/光栅器和真实场景smoke已运行。正式5K得到完整权重、378同位姿查询与18个官方训练原机位图。当前沿官方扩展40K合同接续训练，之后同位姿渲染、分量和连续路径导出均有队列入口。

5K中途图在横移±1m仍可见碎裂和天空暗斑；SH0未消除拖影，背景分量有车辆形状污染。观察作为中途诊断保留，等待40K复核；不修改正式模型及数据。原S1及固定参考扩散未训练或更新。

完整状态逐位加载通过；下一步严格逐位门限失败，固定输入原生重复确认CUDA浮点变化，改用精确状态/RNG/拓扑与实测归一化FP32界限单列工程准入。全部失败尝试与额外计算保留，不计为正式40001更新。

[执行和组件图](../research/omnire_scene065_gpu_20261208/README.md) · [GPU证据](autoresearch/omnire_scene065_gpu_20261208/preflight.json)。本地工作台deliverables/research/OmniRe_scene065_gpu_20261208/index.html。当前阶段保留开机，无电源动作。failure_ledger_refs:S1-FULL-F01；failure_ledger_delta:none；human_verdict:null。

免责声明：当前5K为中途权重，noSMPL和不同拟合划分单列，不据此对完整OmniRe方法或HorizonForge原始三维质量作终局判断。
