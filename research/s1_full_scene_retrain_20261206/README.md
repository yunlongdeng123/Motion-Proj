# S1 三前视完整场景重训

从最佳 S1：D＋影域修正10K（f2473563…82c428）权重初始化新目标，重置Adam。三前视共同训练天空、完整静态背景几何、局部道路薄面及车辆已观测规范空间几何。140拟合时刻/420图，39回归与20增量留出共177评价图。原S1可能见过20增量留出；两组独立报告。

```mermaid
flowchart LR
 A[最佳S1原10K] --> T[完整场景联合优化]
 B[三摄RGB / LiDAR / 标定] --> T
 T --> S[天空 / 背景几何 / 道路 / 车辆]
 S --> G[新增5K数值与图像验收]
 G -->|通过| C[完整状态接续至新增10K]
```

冻结合同见plan.json，分阶段CLI见gpu_commands.json。真实GPU约600秒smoke包含完整保存、评价、恢复和第101步独立重放；工程与正式更新分账。5K所有门限通过才继续10K，失败保留证据，不改门限。
执行目录 `/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206`；本地HTML `deliverables/research/S1_full_scene_retrain_20261206/index.html`。训练恢复须使用现场原字节源码与执行包；Git副本仅归一化行尾，AST与执行版一致。human_verdict保持null。
