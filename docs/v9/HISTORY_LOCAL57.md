# 固定57帧评价与局部历史条件诊断

task：`WS-V9-HISTORY-DUAL57-20261205`。用户恢复57帧probe；原108帧扩展暂停于49个完整帧，原199帧关闭队列不恢复。当前最佳扩散保持固定外观参考C，最佳重建保持S1：D＋影域修正。

```mermaid
flowchart LR
    I[本帧独立静态 / 车辆层] --> L[有效对应与局部输入先验]
    M[过去生成结果 / 独立seed43记忆] --> L
    L --> Q[冻结Qwen-Image-2.1 / 40步]
    I --> C[固定参考C强对照 / seed42]
    R[固定道路与身份参考] --> Q
    R --> C
    Q --> P[透明提取 / 同帧注册 / 原生合成]
    C --> P
    P --> E[分阶段图像与共同域评价]
```

## 方法与强控制

保持最终提示词、模型revision、两张有序条件、40步、CFG1和KV cache。历史先验写入第一张当前输入，第二张仍为固定外观参考；不再把整张历史图作为第三张条件。没有新增提示词增强器调用、模型训练或场景优化。

静态历史按原生深度重投影，用道路平面偏差≤0.3m、当前与供体alpha>0.8筛选；修复候选来自原目标支撑和原生偏紫颜色线索，不读取实拍RGB。先验强度0.5，内向2像素羽化；重采样按有效支撑归一，避免无效边界颜色进入输入。车辆按原生屏幕框对齐，在下部55%用预乘RGBA混合；它是二维输入条件，尚无隐藏三维部件对应。零权重位置连同隐藏RGB保持原输入字节。

测试三种噪声组织，均为显式实验选项，旧manifest的默认seed42不变：

| 方案 | 目标噪声 | 历史来源 | 五帧道路色差 ↓ | 亮度差 ↓ | 车底轮廓IoU ↑ |
|---|---|---|---:|---:|---:|
| 生产C强对照 | 固定42 | 无历史 | 0.238884 | 1.349679 | 0.925078 |
| 独立seed的C对照 | 帧/层确定性独立 | 无历史 | 2.125703 | 6.894825 | 0.726781 |
| 局部历史、独立seed | 帧/层确定性独立 | 自身过去输出 | 1.560533 | 4.218530 | 0.908734 |
| 局部历史、固定seed | 固定42 | 自身过去输出42 | 0.629717 | 2.475561 | 0.818877 |
| 独立记忆流 | 固定42 | 过去C43；不读取目标H | 0.708905 | 3.182870 | 0.825968 |

小样均为raw000–002、112–113，3个道路相邻对、2个车辆相邻对。独立seed先验改善了其配对的弱C对照，但没有超过生产C42。固定42与独立记忆43两组均未通过原质量门槛，后者道路可见误差为C的1.305倍，色差时序差2.968倍。三组历史raw001背景的新进程重放均RGBA最大差0；没有重现此前整图高频RMS约30–37的强颗粒污染。

退化首先出现在背景原始预测：C42色差0.230300，同seed局部历史0.633325，独立记忆0.708323；最终合成分别约0.238884、0.629717、0.708905。不能把这次道路跳变归因于最终合成接口。车辆仍需分别检查原始预测、透明提取与注册，不能用轮廓IoU代替物理接地。

## 执行与停止规则

最后一组保持目标42与记忆43的两条固定流，不递归回灌H，不按实拍评分选seed或选帧。原登记门槛为H/C的道路色差与亮度≤1.25、上部可见误差≤1.15、上部高频RMS≤1.25、可见道路误差≤1.2。小样失败后停止历史路线扩展，**没有运行完整57帧H，也没有运行完整93个供体的记忆队列**。

随后只补齐同一冻结57帧的生产C42：复用34帧65个已有预测，新增23帧46个预测。raw000车辆为空、raw119整帧认可旁路。原独立seed诊断在25个C预测后按完整预测边界暂停，现场与1,000步计算保留；不将它计作有效方法收益。各组调用与重放分账，完整结果和双端资产定位见 [HISTORY_LOCAL57_ASSETS.json](HISTORY_LOCAL57_ASSETS.json)。

57帧共11段真实连续片段，46个相邻对；主要道路评价去除raw118→119锚点边界后45对，车辆再去除原生空对象边界后44对。评分域固定为原生几何、车辆支撑和可见掩码；实拍RGB仅在QUERY评价读取。旧57帧选版raw004–008包含既有实拍RGB整理，必须单列。

## 工程修复与入口

- `native_reference_composition._vehicle_module` 按原记录的处理器SHA查找 `vehicle/cpu_revisions/<sha>/process.py`，补足旧版本检索；保持原算法。108现场因该接线问题中断，CPU恢复到49个完整帧，raw041只完成静态预测；恢复新增扩散0。
- 每对预测落盘后按帧原子发布合成，车辆alpha单独保存；生成与合成状态分开记录。旧控制器错误路径不再重复调用失败的合成函数，避免状态仍显示运行。
- `history_probe_runtime` 对无有效历史、且最终提示词/seed/采样/模型配方/实际有序图像字节完全一致的调用显式复用C；复用新增去噪步为0。raw134/170的新预测显式继承已归档raw112全画布处理策略，原人工接受A素材和旧记录保留。
- `reference_texture` 使用manifest窗口，只计算真正相邻帧；真实数据缺帧与单帧smoke验证空统计为null，不产生NaN或跨缺帧对。

核心入口为 `reference_probe.prepare(..., windows=..., groups=...)`、`reference_inference` 和 `reference_evaluation`。历史策略通过manifest显式选择 `aligned_local_input_v1`、`aligned_local_fixed_seed_v1` 或 `aligned_dual_stream_v1`；完整冻结manifest、控制器和输入保留在仓库外资产，不从当前目录自动恢复旧任务。

```bash
PY=/root/autodl-tmp/envs/qwen-image21/bin/python
ROOT=/root/autodl-tmp/_wsjob/S1_history_dual57_20261205
export PYTHONPATH=$ROOT/code:/root/autodl-tmp/_wsjob/S1_qwen_probe_20261201/compat:/root/autodl-tmp/_wsjob/S1_qwen_probe_20261201/runtime
CUDA_VISIBLE_DEVICES= $PY -m motion_proj.worldsim_v9.reference_evaluation \
  --run $ROOT/run --exports $ROOT/run/exports \
  --source-s1 /root/autodl-tmp/_wsjob/shadow_takeover_20261201 \
  --output /tmp/history57_eval_replay --groups A C
```

`human_verdict=null`，`problem_solved=false`；failure_ledger_refs=[V82-F01,V82-F06]；failure_ledger_delta=updated:V82-F06。GPU按用户要求保持开机。

免责声明：这是同一场景的固定开发帧和小样控制；低分辨率历史、二维几何代理与未训练的条件融合尚未拆成独立消融，不能据此否定经过联合训练的视频或记忆方法。
