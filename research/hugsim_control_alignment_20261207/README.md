# HUGSIM / UniAD 控制与输入对齐

当前：GPU_COMPLETE_WITH_SCIENTIFIC_FAILURES。真实GPU smoke 616.314秒，正式25回合，工程7回合；505次UniAD前向，含309次正式、56次工程及140次冷重放。scene-065的20回合碰撞，公开场景5回合路线偏离。17次静态碰撞均触及trainId8（植被）高斯点，另3次涉及动态车辆。

最新工作台：`deliverables/research/hugsim_control_alignment_gpu_20261207/index.html`。32例/397状态/365决策，2190张实际相机输入像素SHA通过；实际角速度及LiDAR位姿字段、车辆积分与原始碰撞点索引已核验。权重仍为原UniAD发布资产与原S1 f2473563…，训练/扩散更新0。

完整6536项原始证据按SHA无损去重为2162内容块，61个传输分块逐项核验；本地 `D:/worldsim_artifacts/hugsim_control_alignment_gpu_20261207`，工作区 `gpu_extracted` 为该目录的连接。`gpu_archive_acceptance.json`记录完整归档和逐文件验证。旧2.18GB直接传输前缀保留为`raw_full_archive.partial`；正式交付使用完整内容寻址包，全部逻辑文件已经恢复。

架构：归档计划／状态／标定 → 参考点与时序审计 → 环境动力学 iLQR → 固定计划轨迹对照 → GPU 配对复验。
完整组件图与交互轨迹：`deliverables/research/hugsim_control_alignment_20261207/index.html`。

CPU 复验依赖 Python 3.11、NumPy、SciPy；绘图另需 Matplotlib。顺序：

```text
python audit_saved.py
python audit_checkpoint.py
python test_alignment.py
python test_input_contract.py
python run_frozen_grid.py --workers 4
python prepare_gpu_job.py --assemble-only
python build_report.py
node test_viewer.js
```

`audit_saved.py` 读取上轮归档 `../hugsim_native_bridge_20261207/extracted/b48c882331f69c52`。
`audit_checkpoint.py` 只解析本地已核验权重的 pickle 操作码与 ZIP 元数据，不执行 pickle。

GPU 入口（本轮已经执行，勿盲目重启完成队列）：本目录远端位于 `/root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207`。新复现实例先核验清单、依赖和实时资源，使用既有原生环境：

```bash
/root/autodl-tmp/_wsjob/hugsim_native_bridge_20261207/env/bin/python -Bu /root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207/run_gpu_queue.py
```

该入口先组装新的 `gpu_job`，只读引用旧 vendor／环境／资产。旧实验控制器不恢复。队列：原输入冷重放 → 至少 600 秒真实 GPU smoke → 保存／评价／环境恢复和下一帧 RGB → 完整神经历史冷重放与采集开关 → S1 下一阶段入口 → 25 个配对回合。既有资源门限保留；失败时保存现场，继续前须精确审计恢复点。

原作者重放保留其 50 ms 预算；新方法对照统一最多 100 次迭代，取消墙钟截断。五组方法分别为原参考完整求解、环境动力学对齐、加角速度修正、加 LiDAR 位姿修正、再加控制点补偿。每组使用相同公开 easy 案例及 scene-065 的 HUGSIM／S1 × 保留／删除 A9。

GPU队列后的本地取回、数值核对、工作台和Git发布按`gpu_delivery_complete.json`收口。队列不执行电源操作。用户本轮指出GPU早已开机，已实时核验SSH/GPU/启动身份并完成真实队列，不再沿用旧关机记录推断状态。

免责声明：原生规则与显式适配条件分列；当前各回合仍有碰撞或路线偏离，未提升默认方法。静态植被语义不单独证明真实障碍或误判；共享HUGSIM碰撞几何不等于验收S1自身物理场景。控制点补偿使用路径切线估计未来朝向。
