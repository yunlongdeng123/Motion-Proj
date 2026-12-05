# HUGSIM 接口对齐与几何修复

scene-065；A9=actor10。执行 `night_queue.py`，入口环境、正式预算和门限见 `contract.json`。GPU 权重与数据保留于独立现场，代码不从旧任务恢复控制器。

```mermaid
flowchart LR
 R[真实相机 / LiDAR / 地图] --> C[标定 / 时钟 / 坐标协议]
 C --> S[S1 / 三前视 / HUGSIM 渲染]
 S --> P[UniAD / VAD / LTF]
 P --> A[共同控制器 / 自车动力学]
 A --> W[IDM / 占用 / 道路 / 碰撞]
 W --> S
 W --> E[官方评分 / 物理指标 / 轨迹]
 E --> G[道路 / 车辆 / 联合几何修复]
```

上游几何正式更新上限5K；HUGSIM参考为30K道路加30K场景迭代，原作者最后一轮不更新优化器，实际59,998次。真实GPU smoke、恢复、失败尝试与正式更新分别记录。人工评价保持未填写。
