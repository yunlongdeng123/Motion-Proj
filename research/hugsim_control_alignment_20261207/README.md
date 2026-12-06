# HUGSIM / UniAD 控制与输入对齐

当前：CPU_COMPLETE_GPU_PENDING。原生训练、神经读出、既有闭环结果及上游模型保持原文件。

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

GPU 入口：将本目录按清单传到 `/root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207`，先核验包与既有依赖 SHA，确认资源；使用既有原生环境：

```bash
/root/autodl-tmp/_wsjob/hugsim_native_bridge_20261207/env/bin/python -Bu /root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207/run_gpu_queue.py
```

该入口先组装新的 `gpu_job`，只读引用旧 vendor／环境／资产。旧实验控制器不恢复。队列：原输入冷重放 → 至少 600 秒真实 GPU smoke → 保存／评价／环境恢复和下一帧 RGB → 完整神经历史冷重放与采集开关 → S1 下一阶段入口 → 25 个配对回合。既有资源门限保留；失败时保存现场，继续前须精确审计恢复点。

原作者重放保留其 50 ms 预算；新方法对照统一最多 100 次迭代，取消墙钟截断。五组方法分别为原参考完整求解、环境动力学对齐、加角速度修正、加 LiDAR 位姿修正、再加控制点补偿。每组使用相同公开 easy 案例及 scene-065 的 HUGSIM／S1 × 保留／删除 A9。

GPU 队列结束后仍须取回、核验、整理轨迹与分数、Git 发布。队列不执行电源操作。当前 AutoDL 沿用上轮关机状态，本轮没有 SSH 或电源动作。

免责声明：CPU 固定计划求解不构成新的神经闭环；直行可达范围和切线朝向补偿具有相应建模假设。GPU 接线仅完成本地组装及语法／机制检查，真实 CUDA 验收仍待开机。
