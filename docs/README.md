# 文档导航

| 内容 | 唯一入口 | 维护方式 |
|---|---|---|
| 当前阶段、阻塞与执行范围 | [RESEARCH_STATUS](RESEARCH_STATUS.md) | 替换当前快照 |
| task/run 与结果位置 | [EXPERIMENTS](EXPERIMENTS.md) | 每项实验一条索引 |
| 跨版本失败和证据边界 | [RESEARCH_FAILURES](RESEARCH_FAILURES.md) | ID 卡与生成目录 |
| 协作规则 | [AGENTS](../AGENTS.md) | 规则变化时更新 |
| S1 基线与新视角结果 | [轻量汇总](v9/LATEST_RESULTS.md) | 结果、代表图与固定提交链接 |
| v9 分层编辑与时序 probe | [v9 导航](v9/README.md) | 方法、冻结结果、代码与复现合同 |
| 研究规划原则 | [Scaling law](../auto-research_scaling_law.md) | 遵循用户修订 |
| V7.7 问题、协议与证据 | [P0协议](v77/P0_PROTOCOL.md)、[24对象与三时刻结果](v77/P0_RESULTS.md)、[连续视频人工复核](v77/VIDEO_REVIEW.md)、[权重记录](v77/checkpoint_manifest.json) | 方法与证据；当前状态见RESEARCH_STATUS |
| V7.6 收口与失败证据 | [收口与architecture](v76/CLOSEOUT.md)、[P0工程记录](v76/P0_ENGINEERING.md) | 保留历史过程；现行阶段见RESEARCH_STATUS |
| V7.5 问题、输入与收尾 | [问题协议](v75/PROBLEM.md)、[运行准备](v75/PREFLIGHT.md)、[r9收尾](autoresearch/worldsim_v75/downstream_bench/r9-closeout/README.md) | 协议与证据；已退役资产的恢复边界见收尾 |
| V7.4 报告、计划和旧状态 | [V7.4 归档](archive/2026-09/v74-0920/README.md) | 冻结历史 |
| 更早版本和资产恢复 | [归档总目录](archive/README.md) | 按需恢复 |
| 环境与迁移 | [环境](ENVIRONMENT.md)、[迁移](MACHINE_MIGRATION.md)、[第三方](THIRD_PARTY.md) | 按实际环境更新 |

```mermaid
flowchart LR
    R[README 导航] --> S[RESEARCH_STATUS 当前状态]
    R --> E[EXPERIMENTS 实验索引]
    R --> F[RESEARCH_FAILURES 失败索引]
    E --> A[归档报告与 run 证据]
    F --> C[版本 / ID / 失败卡]
    C --> A
    G[AGENTS 协作规则] -.维护约定.-> R
```

同一段进展不再复制到多个文件。历史失败分片保留原文和行号；旧引用路径通过 [迁移表](archive/2026-09/v74-0920/PATH_MAP.json) 或既有归档入口定位。
