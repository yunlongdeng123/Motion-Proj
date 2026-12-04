# 当前研究状态

更新：2026-12-04（Asia/Singapore）。

当前优先级是[固定外观参考C扩展至108帧](v9/FIXED_REFERENCE_108.md)，历史图条件修复与57帧probe按用户最新要求暂缓。范围raw000–099及原raw112–119；原19帧复用，新增89帧双层共178次40步编辑。约14分钟、6次240步真实GPU smoke已通过，峰值显存19.738GiB，进程恢复、原生合成与评价均过；首个正式预测与smoke逐像素相同，正式队列已启动。

用户指定的最佳扩散仍为C，最佳重建仍为S1：D＋影域修正。原evaluation_ABC的C节点逐步追加真实完成帧，新增连续回放页；新增raw011已完成双层生成与合成。后续运行、逐批取回、评价、视频和双端发布由独立控制器与本地观察器执行，实际完成数与阶段以现场status.json、progress.json、collection.json及delivery_complete.json为准。

此次不恢复原199帧控制器，不引入历史参考，不改变C提示词、参考、seed或采样预算。新增训练、PE及场景优化0。此前[历史条件GPU诊断](v9/HISTORY_CONDITION_DIAGNOSIS.md)确认噪声重用触发强颗粒，但新seed仍有保真退化，旧证据保持。

GPU按用户要求保持开机；显存不足停止新调用，不干预其他任务。task=WS-V9-FIXED-REFERENCE-108-20261204；failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=none。
