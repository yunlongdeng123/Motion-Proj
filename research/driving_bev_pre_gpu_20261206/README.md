# 驾驶闭环轨迹工作台：第 2–5 点

主要入口：`deliverables/research/driving_bev_pre_gpu_20261206/index.html`。

本目录只处理下游适配、车辆执行、物理查询、交通交互和评测。既有场景模型与渲染器原样复用。

```mermaid
flowchart LR
  R[归档计划 / 现有相机输入] --> P[坐标、时钟、参考点协议]
  P --> C[原始计划 / 可达计划 / 控制器 v1、v2]
  C --> E[0.05 秒自车运动]
  E --> N[IDM / 道路边界 / 碰撞]
  N --> R
  N --> V[俯视回放 / 响应与接触依据]
  C --> V
```

## 本地 CPU 使用

在 workspace 根目录执行：

```powershell
& '_remote/driving_bev_pre_gpu_20261206/env/Scripts/python.exe' '_remote/driving_bev_pre_gpu_20261206/run_cpu.py'
& '_remote/driving_bev_pre_gpu_20261206/env/Scripts/python.exe' -m unittest discover -s '_remote/driving_bev_pre_gpu_20261206/tests' -v
node '_remote/driving_bev_pre_gpu_20261206/tests/viewer_offline.js'
& '_remote/driving_bev_pre_gpu_20261206/env/Scripts/python.exe' '_remote/driving_bev_pre_gpu_20261206/run_gpu.py' --preflight-only
```

CPU 环境采用现有 NumPy 2.2.6 / SciPy 1.15.3，只在隔离环境新增 Shapely 2.0.7。`--reuse-recorded` 会先核对 72 个原始 episode SHA，再复用已验收的轨迹导出。

工作台可以从 file 路径打开；数据通过本地脚本分片加载，不依赖 fetch、CDN 或服务器。选择 A/B 案例后以相对起点时间同步。空格播放，左右键单步，滚轮缩放，拖动平移，点击车辆查看速度，事件菜单跳到接触或首响应。相机按需展开。

## 数据与指标约定

- 全部位置以米记录；世界是 Waymo 地图对齐坐标。界面使用同一初态的平移和偏航刚体变换，x 前向、y 左向，不缩放物理几何。
- 模型计划参考点为车辆／后轴代理，首点时间为未来 0.5 秒；后续点间隔 0.5 秒。自车框中心偏移 `[1.458, 0, 0.9]`，标称尺寸 `[5.224, 2.05, 1.8]`。周车尺寸保留冻结回合的标注中位尺寸。
- 已执行运动从原控制量按原积分器恢复到 0.05 秒；反应式周车用原控制记录恢复。全部 72 个案例在原采样点核验自车、速度和周车位姿。
- 黄色是原模型计划，绿色是已执行，紫色是同一规划时刻之后实际发生的运动，青色是候选控制器的可达计划。后续实际轨迹包含重新规划；第一点对应承诺执行的 0.5 秒。
- 新控制器先对沿路径距离做受加减速度约束的投影，再优化转向。首步执行保护避免为了远期误差牺牲当前 0.5 秒。原始计划保留。默认仍为 v1，v2 是候选，不自动替换生产接口。
- 固定规划 CPU 对照使用相同世界系计划和周车运动；新控制器产生的自车状态没有重新送进神经网络。相机面板显示原状态的归档参考图。
- `NO_RAW_CONTACT`、`DYNAMIC_OBB_CONTACT` 和 `STATIC_CONTACT_REQUIRES_REVIEW` 分开记录。静态单点接触保留原终止判定；点索引、源观测计数、三维位置、框和道路覆盖可导出。没有通过删点或放宽阈值改变旧碰撞。
- 道路显示原地图 road_edge、road_line、lane 几何以及已知／候选车道范围；候选宽度与实测边界在来源中区分。
- CPU 控制器对照按共同可用规划时域计量，官方 HD 仅展示原 GPU 回合的归档值。CPU 用例不生成新的官方 HD。

## 反应式交通与当前改动

IDM v2 为未受控的回放前车补齐由过去和当前位姿估计的速度，修复原零速回退导致的过度制动。交叉冲突预测使用车道横向偏移、当前朝向与当前自车运动，记录让行原因。自车未来日志不提供给交通控制器。

本地配对用例包括自车制动、切入、交叉冲突、未受控移动前车速度修正；道路与脚本是明确的解析控制用例。它们用于证明响应链路，原 scene-065 正式分支的无响应证据仍保留。

## GPU 执行与验收

用户开卡后已部署独立资源队列 `gpu_queue.py` 和本地验收取回器 `local_delivery.py`。完整实验排在其他既有 GPU 任务后，GPU和主机内存同时满足条件才启动。保活／电源依赖不再被误当成GPU独占锁；仍保留其他任务的电源保护。交付包 `gpu_handoff.zip` 包含代码、CPU 验收回执和合同，不包含 Windows 环境或模型。后续将该包展开至独立现场，保留 `vendor/SOURCE.json` 的源校验；在既有主环境执行，实际模型仍由原 LTF/MMLab 隔离环境加载。

```bash
export DRIVING_RAW=/root/autodl-tmp/_wsjob/hugsim_alignment_20261206
export DRIVING_OUT=/root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206/publication
cd /root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206
/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python run_gpu.py --preflight-only
/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python run_gpu.py --smoke
```

smoke 至少实际运行 600 秒；采集 UniAD/VAD 的真实 3D box API 输出，验证捕获开启／关闭时规划一致、完整历史冷进程重放、状态保存及下一阶段入口。通过后才允许显式执行 `--formal`；合同为 36 回合，UniAD 优先。候选控制器作为诊断版本，正式效果尚待真实反馈验证。

`collect_recorded_gpu.py` 仅运行既有输入的真实模型采集。`run_bounded_probe.py` 是独立限额工程短程；前两次工程接线失败现场保留；修复模块路径及文件缓存内存判定后，真实渲染与UniAD反馈2秒接线已通过，8次前向、4个驾驶时刻。该短程不能替代600秒smoke。完整队列已启动GPU smoke，通过后自动接续36回合。

GPU 输出位于旧现场内的独立 `extension/driving_bev_pre_gpu_20261206` 子目录；不会覆盖旧模型或旧回合。UniAD 跟踪框来自实际顶层 `boxes_3d.corners`，VAD 来自 `pts_bbox.boxes_3d.corners`，通过标定转换到世界系；原始 LiDAR 框角点、分数、类别、可用 track ID 与实际图像同时保留。原 UniAD 实景回合已单独以归档相机输入补采真实跟踪框：16 次前向、12个驾驶时刻、144框，原计划最大差0；独立新案例保留原运动，明确不属于新增闭环。旧记录中的 UniAD detection_count=0 是旧读取层级造成的记录错误，原记录保留。

新回合完成后，用 `import_gpu.py RUN_FOLDER` 将真实输出接入同一轨迹工作台。该入口核验连续运动，保留新采集的识别框；对应相机仍按需加载。

免责声明：CPU 对照和解析交通用例只验证各自声明的输入与机制，新增完整视觉反馈、候选控制器效果及三模型正式对照仍以真实 GPU smoke 和后续36回合为准。自车采用标称代理尺寸；真实碰撞危险性还需要结合测量支撑与接触语义判断。
