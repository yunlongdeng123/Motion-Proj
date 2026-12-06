# 原生场景新机位诊断与5K方案

相机小步扫描与只读控制的可重放源码。当前只完成诊断，训练器处于方案阶段。

![Architecture components](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/architecture.svg)

[完整方案](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/plan_5k.json) · [诊断](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/diagnosis.json) · [CPU复核](../../docs/autoresearch/s1_novel_view_diagnosis_20261207/cpu_verification.json)。

远端现场 `/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207`；本地交互报告 `deliverables/research/S1_novel_view_diagnosis_20261207/index.html`。GPU入口 `gpu_probe.py` 仅渲染完整原生场景及固定颜色诊断；`make_plan.py` 仅生成待执行合同，未提供训练启动器。使用原S1与三摄5K精简权重；HUGSIM复用已有同场景权重。所有车辆保留，物理时刻和相机矩阵逐项配对。

运行时沿用冻结完整场景ops，依赖旧现场实际数据和原生CUDA扩展；本轮RGB缓存使用fp32，旧594图逐像素复现。原始字段和来源清单保存在现场 `evidence.tar`，本地已逐文件验收；Git只归档源码、协议和轻量证据。
