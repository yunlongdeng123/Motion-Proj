# 三目闭环的感知、交通与驾驶评价

[项目页](https://yunlongdeng123.github.io/Motion-Proj/#feedback) · [前一轮 StreetWorld 与物理接入](../streetworld_recam_20261212/README.md) · [动作跟随](worldlens/protocol.md) · [WOSAC](wosac/README.md) · [SimScale](simscale/README.md)

## 数据流

~~~mermaid
flowchart LR
 A[地图、历史、标定] --> B[三维世界状态]
 B --> C[三目前视渲染]
 D[ReCam 外观先验] --> C
 C --> E[视觉跟踪与测距]
 E --> F[自车动作]
 B --> G[邻车决策]
 G --> H[运动积分、地面与接触]
 F --> H
 H --> B
 B --> I[真值与独立评分]
 J[参考轨迹] --> I
~~~

世界状态决定车辆的存在和运动。ReCam 只在深度、对象归属均相符的图像区域提供外观。闭环自车决策读取视觉检测、当前速度和航向。三维标签留在渲染、物理与评分端。

## 视觉与控制

- [单帧筛选](results/screen_recam.json)在 81 个相同状态上复现右侧车辆的 52 次匹配。把裁剪检测并入主视图，匹配增加至 64 次，未配对框从 4 增至 11 个。光流与低分候选必须同时支持轨迹延续，此时恢复至 81 次、仍有 4 个未配对框。[归属复核](results/removed.json)使用目标渲染图层逐帧检查延续框。
- 这不是单帧召回率。连续删除右侧车辆后，残影和误检可让原有轨迹延续规则在 50 帧中误报 26 帧。为此对画面下沿严重截断的新轨迹增加首帧置信度或历史一致性条件。[准入规则复核](results/confirm.json)与初版跟踪独立保存。
- [七组在线观测](results/audit_live01.json)使用 StreetWorld 邻车控制、运动学自车与扫掠碰撞。1.5 秒施加制动，后车在 1.6 秒首次改变加速度，相比无干预轨迹的最大纵向位置差为 0.828 米。1.5 秒开始相机失效，继续行驶在 3.832 秒接触前车，失效保护停车后保留 6.458 米。上面的准入规则是在这批回合后增加的固定轨迹验证。
- [1 秒与 3 秒滑窗](results/windows.json)会改变碰撞与保护停车的评分次序，短窗口下进度项容易饱和。统计时同时保留整回合是否接触、接触时刻与停止原因。
- [动力学敏感性](results/audit_warp02.json)与[双线程复测](results/audit_warp03.json)保留重投影两种 CPU 线程数。未受保护的视觉策略可能因微小输入差异出现不同的后续观测，配对实验固定相同线程数。

## 三种评价分别回答什么问题

[WorldLens 式 15](https://arxiv.org/html/2512.10958v1#S9)用于比较相同时刻、相同相机位姿下的规划。冻结 UniAD 的 1 秒规划相对实拍输入的差异从 0.2431 米降到 0.0979 米。低速段改善，速度至少 1 米每秒的子集从 0.073 米变成 0.077 米。闭环偏移后另比较同一状态下的两组渲染和黑图输入，并[检查实拍位姿覆盖](results/support_live01.json)。[原始规划](results/planning.json)与[滑窗执行轨迹](results/closed_live.json)分开计算。[DriveArena 评分器](https://github.com/PJLab-ADG/DriveArena/blob/bab94c537c6fb2c136caf53604c4a0b9a99efac6/TrafficManager/score_calculator.py)按该提交放入 worldlens 目录，在上游许可下使用。

[WOSAC](https://waymo.com/open/challenges/2025/sim-agents/)每组 32 个联合未来，每个对象 80 步。先用 065 开发，再用两份官方 SDK 样本检验，保留外部转弯场景最优轨迹误差回退和初始接触。[视觉控制组](results/fixed_visual.json)共享随机数，26 个非自车参与者用历史制动与跟车策略。每步从同一旧状态计算全部动作，核验时使用自车轨迹逐步重算其他 26 个对象。

[SimScale](https://github.com/OpenDriveLab/SimScale)用于测试同预算的合成数据增强。每组 1,920 个不同训练样本、三个配对种子、各 900 次更新。模型只读取四帧自车历史。实拍留出 ADE 由 0.639 米增加到 0.838 米，合成留出下降。[首批两阶段 EPDMS](results/sim_screen.json)覆盖 34 组、844 场景。

## 复核路径

公开版本将启动周期与显卡身份作为环境变量 EXPECTED_BOOT_ID 和 EXPECTED_GPU_UUID 读取，运行前设置成本次分配的硬件身份。实验原始回执保留执行端程序摘要。公开文件的摘要见 release.json。

1. 复用同级 streetworld_recam_20261212 的 S1 35K、原始标定、三目缓存、StreetWorld 与检测器环境。运行 visual/continuity.py 与 visual/bridge_flow.py 复算固定观测，visual/run.sh cpu 和 visual/run.sh gpu 后分别指定新的输出名。每组保留原输入摘要、相机观测和动作。visual/audit.py 重放策略并校验逐步积分。
2. 参照 wosac/README.md 生成仅含历史与地图的输入。visual/joint.py 用首帧 RGB-D 重投影，visual/guarded_joint.py 启用里程计约束。用 wosac/vision_bundle.sh 输出官方校验、评分和独立核验结果。visual/start_joint.sh 使用同一时刻的三维场景在线渲染，工程验收与正式采样分开计数。
3. worldlens/protocol.md 给出三目适配、时间历史和动作差异约定。simscale/README.md 给出数据划分、等预算计划、烟测和两阶段汇总。release.json 按研究目录内的相对路径记录文件 SHA-256。

**免责声明**　065 为感知场景转换样本，ReCam 使用离线图像先验。外部 WOMD 检验仅含两段官方公开样本。规划重放沿用三前视与后三路置黑的输入约定。合成轨迹增强结果来自独立的自车历史策略。以上均为本地协议下的实验，未提交公开榜单。
