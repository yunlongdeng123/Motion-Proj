# 当前研究状态

更新：2026-12-03（Asia/Singapore）。

当前交付为 `v9` 分层扩散编辑与局部时序回接，基于 `research/worldsim-v8.2-drivingeditor-v44` 的 `b281da0`。[方法与组件](v9/METHOD.md)、[实验结果](v9/RESULTS.md)、[复现入口](v9/REPRODUCE.md)。

本轮范围：把已有同帧静态 / A20 双层 Qwen 编辑入口、冻结 57 帧 CPU probe、输入合同和结果说明提交到新分支。`repair` 保留来源优先级与弱色晕修复，可选 `luma` 进一步施加有界亮度一致性；核心闪烁和车辆形状一致性仍待改善。当前 `human_verdict=null`、`problem_solved=false`。

工程核对：7 项数值检查通过，9 帧 / 6 变体 / 216 张真实结果像素误差 0。原始输入、模型、原生检查点和完整结果位于仓库外，[资产索引](v9/ASSETS.json)记录恢复位置。训练器及旧 GPU 环境沿用基线。

执行边界：本轮新增扩散与训练均为 0；现有 S1 199 帧逐帧双层扩散任务保持原授权，本次发布不调整其队列、默认结果或电源。按用户当前要求保持 AutoDL 开机。本页不以历史快照推断远端实时进度。

下一步：在固定小样中验证核心区的扩散内约束或联合时序去噪，继续独立报告核心、接缝与车辆区域。failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。
