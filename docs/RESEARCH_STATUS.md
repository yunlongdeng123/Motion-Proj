# 当前研究状态

更新：2026-12-05（Asia/Singapore）。

用户恢复固定57帧probe。三种局部历史噪声策略完成五帧真实GPU小样，均未超过生产固定seed42的C；独立记忆流也未通过原质量门槛，停止扩展历史方案，完整57帧H未启动。方法、强控制与失败证据见 [HISTORY_LOCAL57](v9/HISTORY_LOCAL57.md)。

当前只补齐同一57帧的固定外观参考C：复用34帧65个已有预测，新增23帧46个预测。真实小样、两次进程间续跑、原始历史精确重放、原生合成及评价已覆盖；新进程历史重放RGBA差0，峰值显存19.797GiB。进度以现场status.json与run/progress_C.json为准，完整评价、取回、页面与双端发布继续执行。

原108扩展现场因车辆处理器版本检索缺失而中断，现已用原版本CPU恢复合成到49完整帧，raw041仅静态；该队列保持暂停。错误路径和原子合成接线已修复，新增扩散0。原199关闭队列不恢复。

当前最佳扩散仍为用户指定固定外观参考C，最佳重建仍为S1：D＋影域修正。训练、场景优化、新增PE均0。旧独立seed诊断在25次C预测后按完整边界暂停，额外开销保留、分列；不按QUERY选seed或选帧。GPU保持开机。

task=WS-V9-HISTORY-DUAL57-20261205；failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。最终资产与发布回执见 [HISTORY_LOCAL57_ASSETS.json](v9/HISTORY_LOCAL57_ASSETS.json)。
