# Scene-065 三目前视闭环

2026-12-12 · S1 35K · 10 Hz · raw070–150 · [项目页](https://yunlongdeng123.github.io/Motion-Proj/#feedback)

世界状态是唯一的物理事实来源。RGB 可以改变感知和驾驶动作，场景事件、参与者生命周期和运动更新决定车辆是否在场。颜色分支没有写入物理名单的接口。

~~~mermaid
flowchart LR
    A[地图、车辆、场景事件] --> W[统一世界状态]
    W --> B[StreetWorld 轨迹 IDM 与让行规则]
    W --> P[自行车模型、接地、道路与碰撞]
    B --> U[同步更新]
    P --> U
    U --> R[S1 三目渲染与 ReCam 外观]
    U --> L[测距、三维框、占用、轨迹、奖励]
    R --> C[检测与几何辅助控制]
    L --> C
    C -->|下一步动作| W
    R --> V[WorldLens 时序]
    U --> T[WOSAC 交互特征]
    U --> S[SimScale 舒适度]
~~~

## 主结果

| 方案 | 观测和执行 | 首次后车位置变化 | 后车最大位置差 | 屏蔽视觉匹配后的接触 |
|---|---|---:|---:|---:|
| [在线 S1](eval/r2/eligibility.json) | 原生高斯重新渲染，深度和对象一致时加入 ReCam | 1.7 s | 1.200 m | 2.292 s |
| [深度重投影](eval/r3/eligibility.json) | 正前视使用 35K 深度及可见分层，侧视用静态 LiDAR 和车框近似 | 1.7 s | 1.174 m | 2.292 s |
| [StreetWorld Bullet](official/summary.json) | 原生物理环境，平面地面，三目重投影 | 1.7 s | 1.458 m | 2.100 s |

每行独立配对。制动时段为 1.5–3.0 秒。前两行使用后轴自行车模型，三辆周车和自车调用官方轨迹 IDM，周车按同一状态同步决策，其他对象沿日志回放。图像策略使用 SSDLite 车辆检测、投影三维框辅助匹配和检测宽度修正。照相机与测距观测不改变在场名单。让行组给邻车设置并线请求，因前向间隙不足未执行换道。

在线组中，三目平均相邻帧相似度从原生的 0.9507 变为加入先验后的 0.9429。最小跟车 TTC 从 2.744 秒变为 2.704 秒。[右侧车辆关联检查](eval/r2/attribution.json)和[同位姿对照](eval/r2/matched.json)用于区分检测变化与控制引起的位姿差。两种渲染的 12 个分支都对齐到短日志终点，盲测撞停也取得 99.46% 进度。StreetWorld 的全邻车径向时距包含后车和旁车，WOSAC 跟车时距只针对符合跟车条件的目标。

[官方场景复现](official/README.md)另取 nuScenes 0001 交通元数据和高清地图，禁用高斯观测，三种交通均到达终点。合成双车组、官方场景、用户场景、受控动作分支各自独立。

在完全相同的 81 个状态中，原生底图与运行时 243 个摘要一致。正前车 A9 两组均匹配 81 次，右侧 A3 从 81 次降到 52 次。[29 次关联失败](eval/r2/gates.json)均有交并比超过 0.18 的车辆候选，但这些候选每帧的最高置信度在 0.206–0.296 之间，未达到原有 0.30 门限。未改变正式门限，也未将匹配数当作检测召回率。

## 版本与验收

- 当前结论采用 `r2` 和 `r3`。两者均将后车参考线扩展至起点后方 90 米。原 `r1` 只覆盖后方 10 米，早期后车投影被截断。其代码差异、旧版摘要和评测复跑仅供定位历史，禁止用作当前后车响应。评测子目录根层旧版结果亦属于首次试验。
- 当前两批均为 429 个状态、423 次决策、1,287 个相机视图。两份独立核验使用多边形和射线与线段交点复算 720 方向水平测距、占用栅格、框和控制。[在线组核验](official/verify_r2.json) · [重投影组核验](official/verify_r3.json)。受控周车与其他周车未发生采样帧框重叠。两个回放参与者在 raw070–078 的同一片段重叠。
- 模型更新为零。原 35K 检查点 SHA-256 为 `1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33`。1,539 次高斯渲染包含 243 张源图核对、9 张删车与恢复探针、1,287 张闭环观测。额外的固定状态复核单独记账。
- 评估入口见 [评测说明](eval/README.md)。参考分项由 [WorldLens](https://github.com/worldbench/WorldLens)、[Waymo SDK](https://github.com/waymo-research/waymo-open-dataset) 和 [SimScale](https://github.com/OpenDriveLab/SimScale) 的原始函数计算。

## 从远端现场重放

完整资产和所有模型位于远端。目录依赖 `_wsjob` 下既有的三目 35K、ReCam、场景标定、实测几何、StreetWorld 源码及各子环境。以下为独立新目录重放示例。数据准备由 `prepare.py` 生成并校验 597 路图像缓存，投影库通过 `g++ -std=c++17 -O3 -fPIC -shared project.cpp -o project.so` 编译，已有现场无需重建。

~~~bash
cd /root/autodl-tmp/_wsjob/streetworld_recam_20261212/loop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/../official:$PWD/../official/repo"
../official/venv/bin/python run.py --dest cpu_repeat recam native brake yield blind oracle
bash post.sh cpu_repeat
../official/venv/bin/python online.py gpu_repeat recam native brake yield blind oracle
bash post.sh gpu_repeat
~~~

在线进程只在取得既有 GPU 互斥锁后启动渲染子进程。单次对照入口 `fixed_pose.py` 读取正式在线组的状态，需使用全新输出目录。重放时保留轨迹、观测、标签和原生模型在远端。Windows 工作台由 `build_report.py` 汇总精选媒体和小型指标，`test_report.py` 复核本地打开和三种浏览器宽度。

**免责声明**　ReCam 来源为同机位实拍参考的离线双窗，存在未来帧上下文。自车使用三维框辅助感知。三路影像无法覆盖全部交通对象，侧视存在拉伸与遮挡错位。测距为单层近似。当前单场景结果不能替代独立视觉策略验收、完整 WorldLens、WOSAC 或 SimScale 训练收益实验。
