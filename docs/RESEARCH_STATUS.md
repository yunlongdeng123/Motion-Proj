# 当前研究状态

更新：2026-12-04（Asia/Singapore）。

当前交付为 v9 分层扩散编辑、局部来源保护与生成参考条件，继承 `research/worldsim-v8.2-drivingeditor-v44` 的 `b281da0`。[方法组件](v9/METHOD.md)、[57 帧局部回接](v9/RESULTS.md)、[19 帧 A–D 完成结果](v9/REFERENCE_RESULTS.md)、[复现入口](v9/REPRODUCE.md)。

`S1_reference_conditions_20261204` 已完成 B/C/D 共 105 次正式编辑、57 帧原生合成；另有 8 次真实 smoke、1 次单图精确重放和 1 次三图控制，成功合计 115 次 / 4600 去噪步，失败部分另列。新增 PE 调用、训练及场景优化均为 0。

结论：C 的共享参考相对历史原始预测 A 降低低频色度中位数 22.9%，轮廓 IoU 均值 0.883→0.915；原始 RGB / 高频时序差却增加 30.5% / 48.4%。直接追加原始历史的 D 出现严重背景污染；三图副本控制说明条件数量本身不足以解释失败。外围来源保护改善背景保真，核心细节仍未稳定。生产默认保持，`human_verdict=null`、`problem_solved=false`。

工程闭环：12 项检查通过，A–D 已完成纯 CPU 原生合成、透明提取、注册与评价重放，正式导出和远端逐像素一致。分阶段深色 HTML、事后纹理指标、原始调用、失败记录及资产恢复入口齐备；[资产索引](v9/REFERENCE_ASSETS.json)定位仓库外文件。

下一项研究应在相同分辨率与采样预算下比较小窗口联合生成，再决定参考与时序联合后训练；PE 继续冻结。本轮不启动额外 GPU 对照、普通道路 LoRA 或 PE 强化学习。原 S1 199 帧队列已按用户要求收口于 89/199，不恢复。按用户 2026-12-04 最新指令，全部交付完成后关闭本轮 AutoDL，覆盖此前保持开机安排。关机意图与断连核验另存于仓库外 `S1_reference_conditions_20261204/shutdown_20261204/`。

failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。
