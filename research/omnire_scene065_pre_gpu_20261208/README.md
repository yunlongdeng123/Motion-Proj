# OmniRe 同场景拖影验证 · CPU 准备

2026-12-08。task/run：`OMNIRE-SCENE065-CPU-20261208 / cpu_prepare`。

当前目标是对同一段 scene-065 原始日志训练官方 OmniRe，在与已有 S1 / HUGSIM 相同的相机位姿下观察车辆、杆件与路面的拖影。用户本轮要求先完成 CPU 准备。

```mermaid
flowchart LR
    A[原始三摄 RGB / LiDAR / 标定 / 框轨迹] --> B[官方 OmniRe 场景图训练]
    B --> C[完整模型 / Adam / 采样器 / RNG]
    C --> D[固定相机与时序的原生渲染]
    D --> E[深度 / 形状 / SH0 / 独立实例]
    F[既有 S1 / HUGSIM 同位姿证据] --> E
    G[作者 OmniRe 渲染] --> H[HorizonForge 视频扩散成片]
    H --> E
```

原始日志固定为 `validation/15021599536622641101_556_150_576_150`，不是官方 training 列表中的第 65 场景。原生数据转换保留官方首回波几何、标定、框和掩码操作。v1.4.3 没有 scene flow，以未知标记填充其未参与训练的通道；天空掩码复用已有三摄语义结果。全部 199 时刻、三前视 597 图参与拟合，输入 960×640。

官方代码固定为 DriveStudio `e59bda4fa681f829dbb1d65f0de582b0f633c450`。597 图采用作者建议的 `omnire_extended_cam.yaml`。完整 SMPL 配置和 `OmniRe-noSMPL` 分开保存；后者移除 SMPL 节点，行人使用官方可变形节点，车辆和背景保持原生。完整人体分支需要真实拟合的 `humanpose/smpl.pkl` 和 licensed `SMPL_NEUTRAL.pkl`。

用户提供的 HorizonForge 原视频 raw0/40/80 与当前日志缩放后 PSNR 为 38.53/36.49/36.59dB。三组源视频完全相同，原视频90帧、编辑成片81帧，工作台只同步播放共同81帧。HorizonForge 使用 OmniRe 构建三维条件并经视频扩散修复；其项目页当前显示代码尚待发布。

## CPU 产物

- `contract.json`：唯一冻结实验合同，正式方法、数据角色与工程 smoke 分账。
- `query_packets.json`：6 时刻×21机位×3摄，378个同位姿查询，480×320。
- `configs/omnire_no_smpl.yaml`、`omnire_full_smpl.yaml`：官方方法配置；另有小范围 CPU 加载配置。
- `cpu_data_audit.json`、`cpu_loader_audit.json`、`cpu_contract_audit.json`：全量格式、真实数据加载与查询代码验收。
- `ops/full_state.py`：完整状态侧车，保存模型、Adam、GradScaler、增密统计、误差采样缓存及所有 RNG。
- `ops/gpu_engine.py`：分离的真实 smoke、独立进程冷恢复和正式训练入口。
- `ops/render_queries.py`：原生事实相机18图与同位姿378图分别输出；显式区分官方帧索引和曝光插值时序。

## GPU 阶段执行

远端根目录 `R=/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208`。CPU 阶段不注册自动启动训练的控制器。

```bash
R=/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208
bash "$R/ops/prepare_gpu_environment.sh"
"$R/env/bin/python" "$R/ops/gpu_engine.py" smoke --output "$R/runs/smoke_r1"
"$R/env/bin/python" "$R/ops/gpu_engine.py" formal --output "$R/runs/formal_r1" --stop-index 5000
"$R/env/bin/python" "$R/ops/render_queries.py" \
  --checkpoint "$R/runs/formal_r1/full_005000.pt" \
  --output "$R/renders/5k_native"
```

先完成 PyTorch3D / gsplat 原生 CUDA 编译。真实场景 smoke 至少600秒，压缩工程日历，覆盖前后向、finite loss、显存、拓扑变化、opacity reset、误差缓存、保存、独立进程精确恢复和下一步更新，再通过真实新视角渲染入口。工程模型不进入正式起点。正式训练从原始输入重新初始化，保留官方 seed0、损失、采样、学习率和日历；官方循环索引0…40000，共40001次更新。索引5000检查点实际含5001次更新，作为中途诊断；完整原生基线保留40K配置预算。

本轮环境：Python3.9 / Torch2.2.2+cu118 / NumPy1.26.4 / gsplat1.3.0，PyTorch3D干净源码固定v0.7.5（`2f11ddc5ee7d6bd56f2fb6744a16776fab6536f7`）。与官方早期requirements不同的环境版本如实记录。实际GPU兼容性通过上述原生环境与smoke入口验证，缺依赖仅补入任务隔离环境。

正式运行保存完整检查点，不使用官方模型权重独存的 resume 作为完整恢复。工程恢复可在新目录用 `--resume <full_checkpoint>` 接续；仅日志输出路径可以变化，方法合同保持一致。所有旧日志和失败现场保留。

5K检查点完成同位姿渲染后，接续官方40K合同：

```bash
"$R/env/bin/python" "$R/ops/gpu_engine.py" formal \
  --resume "$R/runs/formal_r1/full_005000.pt" \
  --output "$R/runs/formal_continue_40k"
```

## 拖影判读

1. 先比较原生训练机位与同物理相机查询，记录相机优化、曝光和帧时序差异。
2. 横移从±0.1、±0.25、±0.5到±1、±2米。绕视±15°为大位移压力组，独立归约。
3. raw119/194 前视原位与±1m输出米制光学深度、alpha、深度标准差；实测 LiDAR 只在可验证支持域统计深度误差。
4. 导出三维中心、标准差尺度、四元数、opacity、类别与白车标记，检查厚表面和少量异常核。
5. SH0通过清零高阶系数实现；验证alpha和深度保持相同。静态背景和A9同时输出独立渲染与完整遮挡下的贡献alphaT。
6. 原机位报告拟合集画质；新视角无实拍真值时，展示绑定权重、相机和时序的图像与几何证据，不生成伪真值PSNR。人工verdict保留null，依据结果判断原生几何与扩散修复各自贡献。

## 恢复依赖

保留原始TFRecord、`vendor/drivestudio`固定源码、任务`env`、`data/processed/validation/065`、`records`与`ops`即可进入GPU验收。数据来源、文件清单及SHA在记录中。任务代码与配置另存Git，报告和必要CPU证据双端归档。CPU模式实例保持开机，电源动作0。

failure_ledger_refs：`S1-FULL-F01`。failure_ledger_delta：`none`；本轮是对照准备，没有新的科学失败结果。human_verdict：`null`。原S1最佳重建与固定参考二维扩散未改动。

来源：[OmniRe官方实现](https://github.com/ziyc/drivestudio)，[作者训练配置建议](https://github.com/ziyc/drivestudio#training)，[HorizonForge论文](https://arxiv.org/abs/2602.21333)，[HorizonForge项目页](https://horizonforge.github.io/)，用户提供的本地补充材料。

免责声明：CPU阶段没有新OmniRe权重或GPU渲染，不能判定其拖影是否消失。补充材料的最终成片包含扩散修复，缺独立原始OmniRe视频和精确编辑相机轨迹；不是本次同位姿定量对照。OmniRe-noSMPL不是完整SMPL分支，597张原机位图为拟合集，不与既有留出集混合排名。CPU小图恢复与脚本检查不能替代真实CUDA smoke；当前环境的CUDA扩展和完整训练图均待开卡验收。
