# OmniRe 天空黑斑诊断

任务记录见[研究状态](../../docs/RESEARCH_STATUS.md)和[证据](../../docs/autoresearch/omnire_blackspot_diagnosis_20261208/stage_attribution.json)。

```mermaid
flowchart LR
    A[固定5K / 20K权重及原机位] --> B[官方模型 / 原版评测]
    B --> C[RGB / 高斯 / 环境图 / 不透明度]
    C --> D[CPU精确合成与误差分解]
    D --> E[背景归属 / 近场几何 / 曝光梯度]
    E --> F[交互三维图 / 隔离复现候选]
```

固定原日志15021599536622641101_556_150_576_150，199时刻/597三前视图，DriveStudio e59bda4fa681f829dbb1d65f0de582b0f633c450，原生960×640。既有noSMPL背景与车辆保持原版。

`ops/diagnose_black_spots_cpu.py`读取既有20K分量；`ops/compare_blackspot_stages_cpu.py`比较5K/20K原机位天空的精确合成、同帧实拍天空替换及高斯层移除诊断；`ops/locate_sky_gaussians_cpu.py`在已保存几何中定位近场背景候选。后两种合成使用实拍天空区域作为诊断参照，不写回场景。

`local_delivery/plot_near_sky_gaussians.py`展示候选三维中心、原尺度和旋转轴。`repro_candidate`只改变Affine初始化，补丁使用零上下文格式，在隔离原版克隆中用`git apply --unidiff-zero <patch>`应用；已对固定原版完成只读apply检查。旧权重会重新载入全零隐藏参数，验证修复时应从新目录和新初始化开始。

官方原机位评测通过do_evaluation与render_images，18张960图，仅将视频保存改成PNG。新候选长跑前需真实GPU短程检查曝光梯度、天空遮挡、模型保存、评价、完整状态冷恢复和下一步入口。原版默认检查点为model-only，完整Adam与RNG由既有完整状态工具另行接入并实测。

工作台：deliverables/research/OmniRe_scene065_gpu_20261208/audit20k/index.html。图像/报告包与5K/25K完整恢复资产位于D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208。数据、CUDA环境及原始浮点分量留在AutoDL；记录路径均为实际执行现场。

免责声明：候选投影不等于逐核可见贡献；曝光故障对训练结果的因果影响及修复画质需新分支验证。noSMPL与不同拟合划分单列，不据当前图像做算法排名。
