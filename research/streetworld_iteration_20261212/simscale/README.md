# SimScale 实测与 NAVSIM v2 两阶段评分

[完整对照结果](RESULTS.md) 汇总 225 组正式评分。纯真实组在百分制综合 EPDMS 上获得 15.19 分，仿真数据替换一半样本的混合组为 12.67 分。三个种子的全量得分均下降。[首批 34 组](SCREEN.md) 的小幅增益未在全量中维持。

本实验检验把一半真实训练轨迹换成仿真示范后，短时轨迹规划和两阶段驾驶评分怎样变化。评分采用 [OpenDriveLab/SimScale 固定提交](https://github.com/OpenDriveLab/SimScale/tree/07c3305c5cd4c4d517ce913749bb6f713b81e9b1) 的原生 navhard 数据及评测代码。自研轻量规划器只读取自车运动历史。输入中没有相机、路线、导航意图、周车真值或评测未来。

~~~mermaid
flowchart LR
    A[OpenScene 真实训练日志] --> D[按录制分组]
    B[SimScale PDM 与恢复示范] --> D
    D --> E[每组 1920 个不同锚点]
    E --> F[相同初始化的两种训练]
    P[过去 1.5 秒和当前自车状态] --> G[轨迹规划器]
    F --> G
    G --> H[未来 4 秒 8 个轨迹点]
    H --> I[原版 LQR 与车辆运动模型]
    J[地图 信号 交通参与者] --> K[原版 IDM 反应式交通]
    I --> K
    K --> L[相邻计划舒适度与两阶段评分]
    H --> M[独立留出轨迹误差]
~~~

## 对照设计

- [训练和测试划分](delivery/evidence.json) 使用公开 [OpenScene 日志和 v2.2 两阶段场景](https://huggingface.co/datasets/OpenDriveLab/OpenScene/tree/a76f840b65e972bc45e56c2adced897498e9a026) 与 [SimScale 仿真示范](https://huggingface.co/datasets/OpenDriveLab/SimScale/tree/06a4fc88f48d8c3ac7c16cc1df05f3caab6397ae/SimScale_data)。地图来自 [nuPlan 地图发布包](https://motional-nuplan.s3.ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip)。原始日志按公开 SHA-256 校验，地图按 116 个分段的对象存储校验值核实，另记 SHA-256。
- OpenScene mini 的 64 条日志中有 7 条与 navhard 重合。只取属于官方 navtrain 的 52 条真实日志，共 41 次独立录制，25 次用于训练、8 次开发、8 次最终轨迹核验。同一采集时间和车辆的不同日志片段归入同一组。两类仿真训练日志沿用对应原始录制的划分，另含其他 navtrain 录制。任何 OpenScene/test 录制均不用于训练或开发。
- 每个真实样本包含 12 帧，相邻样本不共享帧。先取 4 帧、间隔 0.5 秒的相对位姿及速度、加速度，再单独计算后续 8 帧相对后轴位姿标签。每个样本的位姿、标签和官方构造结果抽样核对。按内容摘要和去除合成标记的锚点去重。
- [冻结方案](preregistered.json) 中的纯真实组使用 1,920 个真实锚点，混合组使用其中 960 个，加 480 个仿真交通示范与 480 个仿真恢复示范。两类仿真数据分别出自 reaction_pdm 和 reaction_recovery 的 v1.0-4 发布分片。三对种子为 41、157、419。每个模型使用 7,056 个参数，相同初始值、相同批次排列，批量 64，30 轮、900 次 AdamW 更新、57,600 次采样。按每轮的唯一锚点计算数据量。
- 规划器以 28 个历史状态量为输入，经两个 64 维隐藏层输出纵向加速度与偏航角速度，按 0.5 秒积分。训练损失是相对后轴位置与朝向的平滑 L1 损失。模型、优化器和随机状态一起保存。两个工程模型在跨轮次时刻冷恢复并逐值核对下一步损失、梯度范数与更新后参数；所有正式模型冷载复核。
- 实验选择在正式训练前冻结。开发集先比较未筛选混合、额外历史运动特征及按训练标签筛选示范。正式评测固定使用初版网络和未筛选的等比例真实/仿真混合。工程评分只核对运行和一致性。另留有数据增强的补充对照，不纳入正式 EPDMS。

## 官方评分与独立检查

[官方指标文档](https://github.com/OpenDriveLab/SimScale/blob/07c3305c5cd4c4d517ce913749bb6f713b81e9b1/docs/metrics.md) 给出两阶段 EPDMS 及扩展舒适度定义。每组含一对相隔约半秒的真实初始场景，以及一批匹配的第二阶段合成场景对。按[原版代码](https://github.com/OpenDriveLab/SimScale/blob/07c3305c5cd4c4d517ce913749bb6f713b81e9b1/navsim/planning/script/run_pdm_score.py)运行地图查询、基准轨迹、LQR 跟踪、运动学自行车模型和反应式 IDM。每个决策的模拟长度为 4 秒、步长为 0.1 秒。各候选模型使用相同输入，每次评分从同一缓存重新反序列化。

第一阶段使用原始场景，第二阶段使用官方流程生成的候选后续场景。按第一阶段预测终点与候选初始位置计算权重，并计算相邻计划扩展舒适度。每条分支的第一阶段得分乘以该分支的第二阶段加权得分，然后对两条分支和各场景组取均值。每个种子独立聚合，再对三个种子取均值。配对区间使用 10,000 次按录制分组的自助抽样，固定三组种子。

原生评测使用 [native.py](native.py) 合并重复的数据读取和缓存构造，直接调用上游评分、相邻计划和聚合函数。另用 [parity.py](parity.py) 调官方磁盘缓存及原始运行入口，工程种子完整第 105 组的 18 个场景、每个场景 11 项数值和组汇总均与内存版一致。主评测以全部 225 组为目标。预先按散列从每次录制抽一组形成 34 组验收子集，该子集属于全量分数的一部分。

## 复现

远端目录为 `/root/autodl-tmp/_wsjob/streetworld_iteration_20261212/simscale`。既有代码、环境和完整结果留在该目录。解释器位于 `../../closed_loop_hugsim_20261203/ltf_env/bin/python`，通过本目录 deps 与 add 隔离补充依赖。部署使用 Python 3.9.25、nuplan-devkit 1.2.0、NumPy 1.26.4、PyTorch 2.2.2、Shapely 2.0.6。所有运行禁用 GPU。大文件保留在服务器上。

在原目录重新核验已完成的结果可执行以下命令。

~~~bash
bash cpu.sh environment.py
bash cpu.sh summarize.py training
bash cpu.sh summarize.py screen
bash cpu.sh summarize.py full
python3 -B report.py
~~~

新复现时，在同一远端根路径下使用一个空的同级目录，仅复制本目录的 .py 与 .sh 文件，不复制现成回执。环境、AutoDL CPU 亲和范围及网络接入由 [setup.sh](setup.sh)、[cpu.sh](cpu.sh)、[fetch.sh](fetch.sh) 管理。复现按以下入口依次执行安装、官方数据校验、工程恢复与评分、开发实验、冻结、正式训练与全量两阶段评测。

~~~bash
bash run_all.sh
~~~

原现场若在评分途中被中断，可用 `bash cpu.sh driver.py` 重新进入。它检查源代码、划分、训练检查点和评分合同摘要，保留已完成的组。组内被中断时从该组开头重新计算。

## 结果索引

| 文件 | 内容 |
| --- | --- |
| [版本与来源](delivery/evidence.json) | 固定源码、数据校验值、环境、工程与独立复验 |
| [训练验收](delivery/training.json) | 三种子配对、开发迭代与独立轨迹核验 |
| [补充试验](delivery/followup.json) | 额外真实录制中的镜像、低比例筛选仿真及组合 |
| [误差分析](delivery/error_analysis.json) | 已冻结模型在相同输入下的纵横向误差、运动及静止分组 |
| [全量汇总](delivery/full.json)及[配对成绩](delivery/full_paired.json) | 225 组、5,912 场景、35,472 次正式评分及按录制重采样的配对区间 |
| [子集汇总](delivery/screen.json)及[配对成绩](delivery/screen_paired.json) | 34 组、844 场景，204 个组别与模型分数逐项匹配全量 |

本机只需标准 Python 执行 `python -B report.py` 即可复查配对分数。原始轨迹、检查点及逐帧评测缓存留在远端。独立按场景权重重算各组分项的最大误差为 4.44×10⁻¹⁶。实测第一批用时约 1,383 秒，剩余 191 组用时约 3,514 秒，两阶段合计 34,247 个工作进程秒。工程迭代 36,900 次更新及 41 次额外恢复重放、正式 5,400 次更新、补充实验 8,100 次更新及纯真实复算 2,700 次更新分别计数。

**免责声明**　这里验证的是状态输入轻量策略对真实与仿真日志混合训练的响应。它没有使用 ReCam 图像。两阶段分数属于 NAVSIM 伪闭环协议，单独的轨迹误差描述对未来示范的拟合程度。不能据此判定三目视觉策略效果或真实道路部署能力。
