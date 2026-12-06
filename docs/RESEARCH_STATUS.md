# 当前研究状态

2026-12-06 · 最佳 S1 三前视完整场景重训。

当前队列状态：`COMPLETE_WITH_SCIENTIFIC_FAILURES`，当前阶段：`COMPLETE_ADDED5K_GATE_BLOCKED`。

正式新增5K完成，继续门限7/20通过，10K未启动。侧向真实相机改善、支持天空灰区降至0；前视背景退化，天空接缝、道路可见贡献和横移几何未达标。原S1仍为当前最佳基线。真实GPU smoke及恢复共1650工程更新单列，正式5000；新增扩散/策略前向0。

[唯一队列状态](autoresearch/s1_full_scene_retrain_20261206/queue_state.json)，[方法与源码](../research/s1_full_scene_retrain_20261206/README.md)，[失败边界](research_failures/entries/S1-FULL-F01.md)。完整恢复与推理权重已双端核验，原生字段和输入保留；交互报告包含原S1、新5K、HUGSIM同位姿396图及实际相机光心。其他独立驾驶任务运行期间保持AutoDL开机，不干预其控制器。
