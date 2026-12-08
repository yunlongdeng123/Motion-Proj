# OmniRe 同场景原生对照

正式5K及378同位姿渲染完成，精确接续官方40K中。任务 `OMNIRE-SCENE065-GPU-20261208`，无编辑、无扩散、无策略更新。

```mermaid
flowchart LR
    A[validation 原始 RGB / LiDAR] --> B[官方格式与标定]
    B --> C[OmniRe 背景 / 车辆 / 天空]
    C --> D[完整权重与恢复状态]
    D --> E[固定 K / 同一物理位姿查询]
    E --> F[RGB / 深度 / 实例 / SH0]
```

DriveStudio固定 `e59bda4fa681f829dbb1d65f0de582b0f633c450`，原日志 `15021599536622641101_556_150_576_150`，199时刻/597三前视图全部拟合。使用官方 `omnire_extended_cam.yaml` 的40K日历与seed0，索引0..40000共40001正式更新。5K为5001更新的中途检查；正式5K完成后从完整Adam、采样器、统计与RNG接续，不加载工程smoke权重。人体模板和拟合输入未提供，明确采用OmniRe-noSMPL，行人使用官方DeformableNodes。

真实场景smoke两段均超过600秒，覆盖增密/裁剪/透明度重置、误差缓存、完整保存/冷加载和渲染入口。原逐位一致的下一步门限失败并保留证据；已加载状态249382218个标量逐位一致。固定真实输入重复原生CUDA更新也有浮点变化；工程准入改为精确状态/RNG/拓扑加64×FP32 epsilon的归一化浮点界限，实测1.894e-6。未修改正式方法、学习率、采样、预算及科学画质判定。

正式入口：`ops/gpu_engine.py formal --output <new-dir> --stop-index 5000`；接续 `formal --resume <full_005000.pt> --output <new-dir>`。同位姿渲染 `ops/render_queries.py --checkpoint <full-state> --output <new-dir>`；CPU深度与分量入口分别为 `ops/measure_depth.py`、`ops/prepare_diagnostics.py`。连续相机路径用 `ops/render_sequence.py`，其原机位与+1m路径均保留199个真实时刻，不是策略闭环。

本地工作台 `deliverables/research/OmniRe_scene065_gpu_20261208/index.html`。完整权重正取回D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208。远端现场 `/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208`；数据和官方vendor通过父CPU现场链接保留，详见CPU合同。用户要求实例保持开机，无电源动作。原S1最佳与固定参考扩散未改动。

failure_ledger_refs: S1-FULL-F01；failure_ledger_delta: none；human_verdict: null。

免责声明：S1三摄5K使用140拟合时刻，当前OmniRe拟合199时刻，预算、划分及人体输入不同；同位姿参考不能作等预算算法排名。5K不代表完整40K质量，HorizonForge成片包含扩散，不等于其原始OmniRe本身没有拖影。
