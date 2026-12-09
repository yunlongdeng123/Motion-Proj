# ReCamDriving关键40帧对照已完成

四个偏移−1/+1/−2/+2米均按原生121帧、50步、seed0生成，仅评价raw104–143的40帧。3个工程片段与4个正式片段分账。工程恢复从保存的编码输入冷启动重放全部50步，121帧RGB摘要精确一致。正式160张PNG及发布媒体SHA已核验；实际后端为FlashAttention，峰值reserved13.8164GiB。

```mermaid
flowchart LR
  A[实拍121帧] --> R[ReCamDriving现成权重]
  B[OmniRe40K目标机位渲染] --> R
  R --> C[关键40帧乘4偏移]
  C --> V[同编码视频与独立FFmpeg逐帧解码]
  V --> E[身份形状位置标线评审]
  G[独立3D投影包络] --> E
```

最终[报告入口](../../deliverables/research/ReCamDriving_scene065_key40_20261209/index.html)包含4条视频、32张关键帧图和8张时序图。定性图审已记录，几何验收仍待完成，human_verdict=null。原始review_index与媒体manifest保留生成阶段pending字节，科学观察单独保存在scientific_review.json。

实际成功解码160帧的脚本为ops/review_temporal_ffmpeg_remote.py；输入归档内未采用的Windows草稿review_temporal_ffmpeg.py未发布。package_final_gpu_report.py记录输入归档的组装方法，当前最终发布清单以published_tree_manifest.json为准；旧source_manifest.json与gpu_execution_manifest.json保留初次执行快照，不改写历史。

场景及采样沿用native raw/198；相机为物理曝光位姿，未启用曝光插值。本次1719/3949与本机34928是历史现场PID，不可照搬。Windowswatch脚本位于ops/watch_gpu_delivery.py。权重、完整runs、原始数组及latents只留远端，用户KEEP_ON持续有效，电源操作0。

免责声明：定性外观改善不代表三维几何、占用、因果闭环或实时生成验收通过。精确预算与工程验收见completion_integrity_audit.json。
