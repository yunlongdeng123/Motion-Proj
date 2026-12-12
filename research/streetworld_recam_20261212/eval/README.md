# 三目前视闭环评测复现

当前正式结果见 [在线 S1](r2/eligibility.json)和[深度重投影](r3/eligibility.json)。以下复跑说明及根层保留的指标来自修正前 R1，后车参考线过短，相关行为结果仅供追溯。

本目录记录 scene-065 在 raw070–150 的六个 10 Hz 回合。每例保留独立结果。[汇总](eligibility.json) 同时记录输入身份、复跑一致性和完整评测的准入条件。

~~~mermaid
flowchart LR
  A[实拍 / 35K / ReCam 三目] --> B[WorldLens 时序指标]
  C[策略实际接收的图像] --> B
  D[闭环车辆状态] --> E[Waymo 运动与交互特征]
  F[35 条道路边缘] --> E
  D --> G[SimScale 舒适度]
  B --> H[逐例结果与准入检查]
  E --> H
  G --> H
  H --> I[轻量 JSON]
~~~

## 远端执行

在完成渲染并写齐轨迹的回合目录上运行。脚本自动禁用 GPU，按顺序调用三个 Python 环境，读取 JSON 和三目图像，核验输入摘要。只需传入含 `cases/` 和 `frames/` 的目录。

~~~bash
cd /root/autodl-tmp/_wsjob/streetworld_recam_20261212
python3 -Bu eval/run_metrics.py loop/r2
~~~

默认结果随输入目录名写入 `eval/r2/`。同一输入再次评测可用 `--name r2_repeat` 指定新目录。可选的 `--expected` 会检查案例集合，防止队列尚未结束就读取部分结果。完整重放第一组可用以下命令。

~~~bash
python3 -Bu eval/run_metrics.py loop/r1 --name r1_repeat --expected recam native oracle blind brake yield
~~~

原机位配对评测只需独立运行一次。它读取远端留存的实拍、35K 渲染和 ReCam 合成三组 PNG，每组 3 × 199 帧。新结果与已保留的初次结果分开命名。

~~~bash
/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/env/bin/python -Bu eval/worldlens.py --out eval/camera_repeat.json
~~~

## 如何看结果

| 文件 | 内容 |
| --- | --- |
| [eligibility.json](eligibility.json) | 逐例汇总、脚本 SHA、完整评分条件和独立复跑回执 |
| [worldlens_loop.json](worldlens_loop.json) | 真实策略输入的逐相机 ACM、TJI、各例共同前缀及像素核验 |
| [worldlens_camera.json](worldlens_camera.json) | 同机位实拍配对的时序指标、raw98→99 接缝及实拍抖动敏感性 |
| [wosac_2025_features.json](wosac_2025_features.json) | Waymo 1.6.7，含自车、前车 A9、邻车 A3 和后车 |
| [wosac_features.json](wosac_features.json) | Waymo 1.6.1，矩形距离和后向差分的版本对照 |
| [summary.json](summary.json) | SimScale 六项舒适度、路线投影、相对日志位置误差和二维矩形相交 |
| [official_sources.json](official_sources.json) | WorldLens 和 SimScale 源码版本、Git blob 与 SHA-256 |

[StreetWorld 官方结果](https://github.com/zju3dv/StreetWorld)按 nuScenes 650 场景汇总 NC、DAC、TTC、COM、RC 和 RE。本目录分别对接以下三个项目。

**WorldLens**　[论文第 9 节](https://arxiv.org/html/2512.10958v1#S9)采用 DriveArena 环境和规划器评动作跟随。本次使用[官方时序模块](https://github.com/worldbench/WorldLens/blob/fa6c5ff177e99d0d5b126f238ca42a430982b19a/worldbench/videogen/generation/temporal_consistency/temporal_consistency.py#L38-L129)及其 224 像素中心裁剪，按相机计算后取均值。ACM 同时考虑相邻帧与首帧，TJI 衡量归一化特征抖动，TJI 分数随抖动增大而减小。只有原机位实拍可以逐帧配对计算 TS。第 91 行对生成特征再次计算参考抖动，相对抖动因子恒为 1。`native_ts` 保留上游结果，`ts_if_gt_tji_used` 单列改用实拍抖动后的敏感性。实拍参与了 ReCam 条件输入。闭环变位后的输入单独计算 ACM 与 TJI。

**WOSAC**　以 [Waymo 1.6.7](https://pypi.org/project/waymo-open-dataset-tf-2-12-0/1.6.7/) 的中央差分、圆角矩形与道路边缘函数为主。先平移至初始自车中心再转 float32。对象间有符号距离小于 0 表示重叠，道路边缘有符号距离大于 0 表示越界。跟车 TTC 上限为 5 秒，包含无有效前车的情况。仅统计速度有效时刻，81 状态有 79 个 TTC 样本。碰撞检测按未来 80 步独立统计。[官方提交协议](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/utils/sim_agents/submission_specs.py)要求同一场景 32 次联合推演、10 Hz、每次 80 个未来时刻和全部初始有效对象。本次主例最初有 27 个对象含自车，5 个中途缺失，另有 4 个新出现。原始数据属于感知片段，缺少对应的 WOMD Scenario、预测对象列表和交通灯状态。交通灯违规保持空值。

**SimScale**　运行[原版六项舒适度函数](https://github.com/OpenDriveLab/SimScale/blob/07c3305c5cd4c4d517ce913749bb6f713b81e9b1/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_comfort_metrics.py#L351-L379)。车辆轴距 2.8 米，后轴至几何中心 1.458 米。按后轴速度和解缠偏航角做中央差分，端点用单边差分，后轴横向加速度取车速乘偏航角速度。分别计算整段和完整 4 秒窗口。[SimScale 论文](https://arxiv.org/abs/2511.23369)采用 NAVSIM v2 的 [EPDMS](https://github.com/OpenDriveLab/SimScale/blob/07c3305c5cd4c4d517ce913749bb6f713b81e9b1/docs/metrics.md)，需要配套场景缓存、人工驾驶历史、相邻计划、道路和信号约束，navhard 另需第二阶段场景及聚合权重。

第一组中，关闭视觉输入的回合在 2.2913 秒与 A9 碰撞，提前结束于第 23 步，六项舒适度仍全部通过。六例在 8.2225 米日志路线上的最近点投影进度都为 99.46%。这条短路线很快达到终点附近，继续向前行驶也会投影到同一位置。应结合接触时刻、车距、TTC 和相对日志末帧误差判断。

## 运行依赖

远端三个解释器路径见 [run_metrics.py](run_metrics.py)。已有依赖均留在评测目录下，可直接运行。再次部署时用 [fetch_sources.py](fetch_sources.py) 获取固定提交的最小源码集合并按 Git blob 校验。已有工作目录不需要重复下载。

| 路径 | 依赖 |
| --- | --- |
| `deps/` | nuplan-devkit 1.1.1，与 motionproj 环境中的 NumPy 2.2.6、SciPy 1.15.3 和 Shapely 2.0.7 配合 |
| `waymo_167/` | waymo-open-dataset-tf-2-12-0 1.6.7、scikit-learn 1.2.2、SciPy 1.10.1、joblib 1.3.2、threadpoolctl 3.2.0 |
| `tf213/` | tensorflow-cpu 2.13.0、tensorflow-probability 0.21.0、NumPy 1.23.5，与 dggt_data_cpu 原有 1.6.1 环境分开 |
| `wl_deps/` | [OpenAI CLIP 固定版本](https://github.com/openai/CLIP/tree/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6)、loguru、ftfy、regex、decord、matplotlib，使用 ReCam 环境的 PyTorch 2.7.1 |
| `assets/ViT-B-32.pt` | 远端 CLIP 权重，SHA-256 与原版 WorldLens 下载地址内的摘要核对 |

**免责声明**　`verification=PASS` 表示输入、脚本与结果交叉核验通过。上述数值是单场景分项诊断，完整 WorldLens 动作跟随、WOSAC Realism 和 SimScale EPDMS 均保留空值。
