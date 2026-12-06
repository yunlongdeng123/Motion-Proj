# 新视角四项补充诊断

冻结用户最佳原S1：D＋影域修正10K，以及既有三摄完整场景新增5K，检查scene-065的raw119/194、原机位与横移±1m；所有车辆保留。

![Architecture components](../../docs/autoresearch/s1_geometry_components_20261207/architecture.svg)

新增366次只读raster，无训练、扩散或下游模型调用。12张完整RGB与上一轮像素完全相同，另一次冷恢复重放12组完整float RGB/alpha完全相同。SH0同时关闭静态/车辆高阶球谐，12组深度/alpha不变；独立实例与完整遮挡可见贡献分别导出。最近白色SUV为A9/actor10，右侧白色皮卡为actor8。

原生GPU入口依赖冻结S1恢复运行时与旧完整场景ops：`/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/ops`，Python为`/root/autodl-tmp/envs/drivingeditor/bin/python`。先`gpu_components.py`，再`gpu_shape_mass.py`；本地CPU脚本`analyze_components.py`、`build_report.py`、`verify_components.py`、`verify_report.py`生成交互报告及独立归约。源码不创建训练队列。CPU路径支持环境变量覆盖；真实Chrome检查使用本机Chrome与SwiftShader WebGL。

当前交互报告：`deliverables/research/S1_geometry_components_20261207/index.html`；远端现场`/root/autodl-tmp/_wsjob/S1_geometry_components_20261207`，完整原始数组在`evidence.tar`及`shape_mass.tar`，本地均保留。原最佳权重和旧报告未改。

[诊断与数据口径](../../docs/autoresearch/s1_geometry_components_20261207/diagnosis.json) · [独立CPU验证](../../docs/autoresearch/s1_geometry_components_20261207/cpu_verification.json) · [真实Chrome验证](../../docs/autoresearch/s1_geometry_components_20261207/verification.json)。

免责声明：本轮两回归时刻、前视、±1m平移不代表所有机位；高长短比本身不判错，道路误差限稀疏静态LiDAR支持域。人工verdict保持空，新5K训练未实施。
