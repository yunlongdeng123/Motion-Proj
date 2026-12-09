# 当前研究状态

更新：2026-12-09（Asia/Singapore）。

当前阶段：scene-065 新视角视频修复的已完成结果整理与技术路线选择。S1：D＋影域修正 10K 继续作为用户指定最佳重建；固定外观参考扩散继续作为用户指定最佳扩散。结果、覆盖口径与代表图统一见 [轻量汇总](v9/LATEST_RESULTS.md)。

OmniRe 三前视官方扩展配置已完成 40K；ReCamDriving 已完成 ±1m／±2m 四组关键 40 帧评阅、完整冷恢复重放及独立视频解码。支持下一阶段采用离线视频先验修复，再做多视角／实测深度筛选和三维绑定。StreetCrafter 与 PRG-Fusion 神经推理尚未启动。

本次更新范围为文档、结构化结果与 4 张代表图。完整视频和既有报告通过固定提交访问；权重、checkpoint、runs、原始深度及高斯参数保留远端。远端保持开机，用户 KEEP_ON 指令有效；不恢复历史控制器。

task/run=`NovelView_video_priors_20261209 / key40`；human_verdict=null；failure_ledger_delta=none。

免责声明：当前 ReCam 结果为离线条件视频的定性改善，三维绑定、物理查询与因果闭环验收尚未完成；两条 S1 最佳基线定位保持原有语境。
