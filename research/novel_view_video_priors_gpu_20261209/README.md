scene-065 · ReCamDriving GPU 执行源码快照
========================================

本轮固定 OmniRe-noSMPL 40K 重建，评价 raw104–143 共40帧、10Hz，横移 −1、+1、−2、+2米，共40×4帧。ReCamDriving 使用真实 raw64–184 的121帧上下文，保持原生50步采样、seed=0。GPU为32GB级 RTX4080 SUPER，PyTorch FlashAttention 已在真实前向中确认。

```mermaid
flowchart LR
  A[真实121帧视频] --> C[ReCamDriving 原生50步]
  B[OmniRe40K同机位横移渲染] --> C
  C --> D[四偏移关键40帧]
  D --> E[身份 形状 位置 道路一致性评价]
  E --> F[后续技术路线判断]
```

归档时处于 ENGINEERING 阶段，科学评价为 PENDING。smoke_a 正在原生50步采样；当次观测每步约30.5秒，单次50步约26分钟，工程验收加正式队列预计约3小时。时间为运行估计，不能视为任务已完成。

OmniRe 条件渲染沿用 native 时间 raw/198，不做曝光时刻插值；不得把保存的曝光时间字段表述成实际启用了曝光插值。

源码来自远端当前实际文件，详见 source_manifest.json；render_video_conditions.py 为 f571ce6c01738c2c98db0e6600c963e70cef2d53f7656e331ec2cb72c1ac6868，不包含本机后续恢复草稿。本目录同时保存当时的 gpu_execution_manifest.json 与 KEEP_ON.json。

本次现场PID：远端队列1719、交付控制器3949；Windows本机watch为34928。PID仅用于追溯本次现场，新启动不可照搬这些PID。watch_gpu_delivery.py 是 Windows 本机脚本，不在远端Linux执行。

远端现场：/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209。用户明确要求 KEEP_ON，远端保持开机。模型权重、完整runs、原始张量及恢复状态均只留远端；本提交仅含代码和轻量元数据。

免责声明：此提交是正在执行的工程现场快照，没有生成效果或闭环能力验收结论；最终效果以正式队列完成后的配对结果为准。
