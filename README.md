# Motion-Proj / WorldSim

驾驶场景重建、物理查询及下游仿真研究代码与证据库。

- [最新结果汇总：S1 重建、固定参考扩散与 ReCamDriving 新视角修复](docs/v9/LATEST_RESULTS.md)。

- [v9 分层扩散编辑与参考条件](docs/v9/README.md)：组件、57 帧局部回接、19 帧 A–D 结果与 CPU 复现。

v8.1 从预训练 SVD、RAFT、ProPainter 出发独立复现 Seen-to-Scene 的传播与生成训练体系：[阶段路线与 P0](docs/v81/SEEN_TO_SCENE_P0.md)。源码 ZIP 排除 `docs/autoresearch` 历史附件；完整证据仍可在 GitHub 和继承的 v7.7 提交中浏览。

- [v8.2 DrivingEditor 排错证据与代码](docs/v82/DRIVINGEDITOR_DEBUG_HANDOFF.md)。
- [当前研究状态](docs/RESEARCH_STATUS.md)：唯一当前状态入口。
- [文档导航](docs/README.md)：实验、失败、报告与归档。
- [跨版本失败资产](docs/RESEARCH_FAILURES.md)：旧版本和 V7.4 的结论与证据。
- [实验索引](docs/EXPERIMENTS.md)：按 task/run 查运行记录。
- [协作规则](AGENTS.md)与[研究原则](auto-research_scaling_law.md)。

历史报告与实验计划保留在 [docs/archive](docs/archive/README.md)，不能据其中的待办自动启动研究。
