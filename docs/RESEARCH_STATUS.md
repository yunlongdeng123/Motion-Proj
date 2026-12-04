# 当前研究状态

更新：2026-12-04（Asia/Singapore）。

当前最佳扩散基线按用户评价为固定外观参考 C；最佳重建基线为 S1：D＋影域修正。C 的 19 个真实完成帧已加入原 evaluation_ABC，保留两个57帧保护方案与全部旧节点。[完成结果](v9/REFERENCE_RESULTS.md)、[最新失败追查](v9/HISTORY_CONDITION_DIAGNOSIS.md)、[原始资产](v9/REFERENCE_ASSETS.json)。

此前 B/C/D 正式 105 次编辑及 10 次 smoke / 工程控制全部交付。新追查新增 GPU 推理、PE、场景更新和训练均为0。35次D调用中31次带历史，全部与供体使用相同seed42、目标尺寸和时间步；两窗口首个供体与 C 输出像素差0。实际执行源码的条件编码为 posterior mode，目标噪声从重新设seed的Generator抽样。结合官方仓库及Diffusers issue，初始噪声重用是当前首要待验证机制。

下一步已准备固定供体 raw000 / raw112、目标 raw001 / raw113、seed43 /12345 的 C/D 配对，共8次 /320步。seed42复用既有结果，先查噪声冲突；若仍失败再查alpha单变量与缓存。不立即启动联合视频生成或后训练。

当前远端无卡开机。8个输入已完成CPU dry-run，状态 `WAIT_USER_GPU_START`；无后台控制器或自动执行队列。用户开GPU并指示继续后才运行。本轮无电源动作，原199帧任务仍收口89帧，不恢复。

failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。
