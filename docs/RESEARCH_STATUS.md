# 当前研究状态

2026-12-06 · scene-065 HUGSIM 接口对齐与原始 S1 几何修复。

当前队列状态：`COMPLETE_WITH_SCIENTIFIC_FAILURES`。先完成 UniAD/VAD/LTF 物理协议、三维查询、IDM 和同场景72回合评测，再进入道路2K、车辆2K、联合1K的几何分支。正式与 smoke 分账，科学门限失败阻断依赖阶段。

原始 S1 父模型为 f2473563…82c428；本轮几何分支仅使用真实 RGB、LiDAR 和标注，扩散监督0。HUGSIM 参考采用官方车辆模板、官方训练架构及实测 LiDAR/SegFormer 预处理；不把适配预处理写成作者原始预处理。

[唯一执行状态与证据](autoresearch/hugsim_alignment_20261206/queue_state.json)。完整数据、权重和 HTML 在 `/root/autodl-tmp/_wsjob/hugsim_alignment_20261206`，本地报告为 `deliverables/research/hugsim_alignment_20261206/index.html`。

最新电源安排见 `queue/power_policy.json`：全部可推进任务、CPU交付、本地SHA核验与Git验证完成后，核对其他任务并执行官方关机；旧KEEP_ON回执保留。不恢复旧控制器。旧研究状态原字节保存在 [归档](archive/2026-12/STATUS_BEFORE_HUGSIM_ALIGNMENT_20261206.md)。
