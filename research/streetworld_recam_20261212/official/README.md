# StreetWorld 交通物理复现

当前后车结论采用 [在线组](loop_metrics_r2.json)和[重投影组](loop_metrics_r3.json)。本目录 R1 为路径修正前的历史诊断。逐帧官方回放留在实验现场，公开版本仅含汇总。

[官方代码](https://github.com/zju3dv/StreetWorld/tree/73846ed44eadf3767f59d4fd08a7e6ef86f91d0b) · [项目页](https://zju3dv.github.io/StreetWorld/) · [场景来源](https://huggingface.co/datasets/lvchangfu/streetworld-benchmark/tree/830f6f5066dae7b57a1ff89f32b3fbbd1821a76f/nuscenes) · [执行摘要](summary.json)

```text
nuScenes 0001 交通元数据与高清地图 → 专家 iLQR → ScenarioEnv 与 Bullet → 碰撞与评分

scene-065 车辆与车道 → ScenarioEnv 与 Bullet → 自车与周车位姿 → 碰撞与评分
                             ↑                    │
                       自车与交通控制               ↓
                             ↑               三目 ReCam 重投影
                             └── 轨迹 IDM ← SSDlite 与三维框关联
```

## 结果

- 回放、轨迹 IDM 和 地图 IDM 在 0001 均由专家 iLQR 完成 196 次决策、980 个物理步。三者均到达终点，TTC 至少 5 秒的时间占比分别为 14.29%、9.69%、13.27%。本组读取官方六项元数据和高清地图，关闭高斯观测。
- 双车干预 使用合成直路，初始车距 30 米。前车在 1.5 秒制动后，轨迹 IDM 后车在 1.7 秒首次出现位置差，最大 6.12 米。固定回放的后车位置差始终为零。
- scene-065 在官方物理环境中使用三路离线 ReCam 图像，经深度和物体位姿重投影。正常组 与 制动组 均运行 8 秒。盲测 保留 A9 的刚体，检测器在碰撞前的 21 步均匹配到 A9，传给自车控制器的匹配数为零，第 21 步发生车辆碰撞。三组的 4,459 个决策时刻交通对象均通过刚体与日志 ID 核对。制动后后车位置差最大 1.458 米。正常组独立冷重放全部 80 步一致。
- [R1 轨迹评分](loop_metrics_r1.json) 使用官方 [MetricCalculator](https://github.com/zju3dv/StreetWorld/blob/73846ed44eadf3767f59d4fd08a7e6ef86f91d0b/streetworld/misc/metric_calculator.py) 复核另一套自行车模型的轨迹。8 个解析用例和六组独立复算均通过。首帧仅锚定进度，RE 使用 80 km/h 作为最大速度。参考线长约 8.22 米，撞停前已接近终点，应同时查看 NC 和 TTC。

## 执行

实际远端目录为 `/root/autodl-tmp/_wsjob/streetworld_recam_20261212/official`。以下命令在该目录执行。原版仓库、两个子模块与环境均位于远端。新输出请使用新文件名或空目录。实际运行使用 Python 3.10.8、Torch 2.1.2+cu118 和只读系统包，本地隔离环境新增依赖见 [requirements_cpu.txt](requirements_cpu.txt)。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$PWD/repo:$PWD/repo/submodules/trajdata/src:$PWD/repo/submodules/st-renderer/src"
venv/bin/python bridge.py
venv/bin/python score_cases.py
venv/bin/python run_native.py --policy replay --output check_replay
venv/bin/python run_native.py --policy trajectory --output check_trajectory
venv/bin/python run_native.py --policy idm --output check_idm
venv/bin/python run_recam_bullet.py --branch recam --output check_recam
venv/bin/python run_recam_bullet.py --branch brake --output check_brake
venv/bin/python run_recam_bullet.py --branch blind --output check_blind
venv/bin/python score_cases.py --cases ../loop/r2/cases --output loop_metrics_r2.json
venv/bin/python audit.py
```

全新环境使用固定提交克隆上游仓库到 `repo`，初始化 `submodules/st-renderer` 与 `submodules/trajdata`。安装表列依赖后执行 `fetch_metadata.py` 获取官方场景头部元数据及地图，再执行 `native_pair.py` 创建合成双车记录。三目试验另依赖同级 `loop` 目录的已验证缓存、位姿标注、投影库和模型。审计脚本针对原存档目录 `native02`、`bullet03` 和 `../loop/r1`。

读取评分 JSON 的 `cases[case_id].metrics` 即可取得 NC、DAC、TTC、COM、RC、RE 六项比率。可选 `--trace` 保存逐步复核信息。每例的 `sha256` 指向被评分源文件，`independent_max_abs_error` 表示独立公式与官方输出的最大绝对差。

**免责声明**　本次复现覆盖官方物理框架、交通策略和评分。官方示例的 ST 高斯渲染、完整排行榜及官方 Waymo 资产没有在本组运行。scene-065 采用自定义平面地面和 Waymo 车道中心线，自车策略依赖仿真几何先验及视觉匹配，部分视野需要近邻补全。原版静态优化会让 T24 超过日志寿命，最终接入保留其回放更新。Bullet 的物理终止观测可能沿用上一帧，清理时有分离警告。原版参与者随机采样独立于部分环境种子，冷重放结论仅适用于明确核验的分支。
