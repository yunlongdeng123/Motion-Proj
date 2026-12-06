# HUGSIM 原生闭环与 scene-065 上游接入

固定 HUGSIM `62c690d39fd90020e68a196bd8bcc1c4d4191f2e` 与 UniAD_SIM `5fb279e39912a5ac7f58e00d56b065cadcd0a749`。
先执行 scene-0383 原生 easy/medium/hard/extreme，再把 scene-065 输入接入同一仿真入口。

```mermaid
flowchart LR
    A[官方场景 / S1 场景] --> B[HUGSIM 原生环境]
    B -->|相机| C[UniAD 官方客户端]
    C -->|计划| B
    B --> D[轨迹 / 录像 / 碰撞]
    D --> E[既有轨迹工作台]
```

原生基准、上游接入、控制坐标诊断、自定义 36 回合分别归档。正式记录保留官方停止条件；短程 smoke 单列。

## 入口

- `run_native_episode.py --level easy`：原生公开场景。
- `native_queue.py`：真实 GPU smoke、历史冷重放、关闭诊断一致性、保存/恢复及四档正式基准。
- `prepare_scene065.py`：读取既有 scene-065，转换相机、地面参数、车辆尺寸/位姿与原生交通配置；不训练。
- `bridge_queue.py`：原生参考/S1 渲染的同规则保留/删除 A9 对照。
- `run_control_diagnostic.py`：单独标注的参考朝向坐标修正；不是原样官方成绩。
- `recover_native_perception.py`：从完整已保存输入历史补采真实识别，要求原规划与预处理张量一致；旧记录保留。
- `export_native_viewer.py` / `build_workbench.py`：导入原有轨迹工作台组件，修正自车尺寸与坐标展示。
- `audit_native_contacts.py`：把触发点映射回源高斯索引、语义与不透明度。
- `package_native.py`：完成 GPU 工作后的来源、图像、状态、原始输出及 SHA 归档。

Windows 的 `build_workbench.py` 需要原项目已有 `driving_bev_pre_gpu_20261206/web`；远端执行采用任务独立 `env/bin/python`，UniAD 采用既有隔离 mmlab 环境。路径与权重见每回合 `launch.json` 和 `execution_manifest.json`。

## 一致性口径

HUGSIM 原生自车长宽高为 3.0/1.6/1.5 米，更新周期 0.25 秒。背景接触为车体体积内有效语义高斯点严格超过 100；车辆接触为平面矩形相交。官方评分仍使用原始 `data.pkl` 的步后锚定计划；工作台另显示输入时刻的原始模型计划。

scene-065 首轮对照共用既有 HUGSIM 语义碰撞场景、原生车辆控制/交通/评分和实际三前视标定，仅替换渲染。S1 恢复用户原始 10K `f2473563…82c428`，车辆位姿由当前原生规划器驱动，删除同时退出车体及关联阴影。S1 未提供的相机语义字段为未使用的零值，未作为碰撞依据。

原生 `traj2control` 交换计划 XY 后仍用交换前的坐标计算参考朝向。只读直行测试测得 90° 参考朝向差。诊断分支只修正此参考朝向，保留原 iLQR 求解器和其他规则；原生结果不覆盖。原求解器的 50ms 墙钟预算也使同输入控制出现小幅差异。

识别补采读取模型实际顶层跟踪/检测头字段，支持空跟踪框；完整输入历史冷重放检验规划和预处理张量，不修改车辆实际轨迹。

免责声明：单场景、单次同规则对照不构成总体排名；本轮共享碰撞几何用于隔离视觉输入影响，不代表已验收 S1 自身的物理占用或道路语义。
