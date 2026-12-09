scene-065 视频先验与技术路线选择，CPU准备
========================================

共同评价仅 raw104–143，共40帧，10Hz，右移 −1、+1、−2、+2m。目标为数据实例3，UUID `NTjq-OhZ_97OMJ4xwJAxXg`。基线固定为 OmniRe-noSMPL 官方扩展配置40K；不增加场景或视频模型训练。

```mermaid
flowchart LR
  A[真实视频与参考图] --> R[ReCamDriving]
  B[OmniRe40K目标机位渲染] --> R
  C[运动补偿后的实测LiDAR] --> S[StreetCrafter]
  A --> S
  B --> P[PRG区域融合]
  C --> P
  Q[重建区域可靠性] --> P
  R --> E[同一40帧身份与几何评价]
  S --> E
  P --> E
  E --> D[决定三维修复教师或几何融合路线]
```

优先级为 ReCamDriving、StreetCrafter、PRG-Fusion。ReCam现成权重固定121帧，上下文为 raw64–184，实际评分40帧；Street采用两个25帧窗口；PRG采用93帧原生窗口，并需80GB级显卡和场景可靠性标签适配。

远端现场为 `/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209`。运行环境分别为已有 OmniRe 的 `env/bin/python` 和新现场的 `env/bin/python`。GPU阶段先用 `ops/render_video_conditions.py` 渲染条件，再运行 `ops/run_recam_keyclip.py --offset 1 --stage engineering`。正式入口强制要求真实GPU smoke回执；CPU准备不会创建或伪造该回执。

网络按来源配置：PyPI优先清华镜像并禁用额外慢源，已完成wheel留远端复用；Hugging Face使用镜像载荷和SHA校验，官方元数据可通过AutoDL学术加速或显式 `NOVELVIEW_HTTP_PROXY`。不记录过期LocalTUN端口作为默认配置，不将学术代理全局套到pip。

CPU核验包括真实输入的内参、时间轴、横移符号、三维轨迹包络、公共视场、原生视频读取与裁剪、原生测试及公开模型/VAE的严格CPU加载。HTML报告与实际回执提供结果；CPU加载不包含神经前向。

权重、完整环境、点云、深度和实验原始数组均保留远端。报告只使用精选图片、40帧实拍预览、指标和轻量回执；本机媒体存放D盘。

免责声明：CPU阶段没有生成效果结论。跨方法结果用于研发路线选择；新视角没有实拍RGB真值，三维包络与稀疏LiDAR不是完整轮廓真值。视频先验读取整段参考，仍需跨视角与三维绑定后才能用于因果闭环。
