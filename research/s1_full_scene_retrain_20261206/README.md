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
正式新增5K已完成，20项继续门限7通过、13未通过，新增10K未启动。侧向PSNR提高约7.70/7.60dB，已支持天空灰区降至0；天空色块、道路所有权与横移几何尚未通过。原S1仍为用户最佳基线。完整恢复权重及精简推理权重已取回本机D盘并验SHA，运行时依赖见权重侧档。

执行目录 `/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206`；本地HTML `deliverables/research/S1_full_scene_retrain_20261206/index.html`。训练恢复须使用现场原字节源码与执行包；Git副本仅归一化行尾，AST与执行版一致。human_verdict保持null。

传感器入口：`control/render_full_scene.py --checkpoint /root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/weights/added5k_inference.pt.gz --output 全新目录`，stdin/stdout JSONL，显式OpenCV相机到世界矩阵、像素K和独立物理秒；支持source/map坐标、删/移车、外部交通位姿。输出RGB/alpha/期望光学深度/方差/所有者可见权重。24组原生评价RGB像素差0。

[继续判定](../../docs/autoresearch/s1_full_scene_retrain_20261206/gate5k.json) · [失败边界](../../docs/research_failures/entries/S1-FULL-F01.md)。

免责声明：同位姿HUGSIM396图采用道路/场景各30K迭代，资产不同，不作为同预算排名。视角探针含raw170训练时刻；绕视实际位移4.4–19.5米，单列压力组。原固定参考二维扩散未参与本轮训练，未观测完整车面仍需独立三维先验验证。
