# OmniRe scene-065 40K 最终横移结果

沿原官方扩展配置完成到索引40000的训练，保留完整状态、Adam、采样器和RNG。新增恢复段25001…40000共15000次更新；此前未保存的4343次更新另计为重放，最终有效日历40001次，未修改学习率、损失、采样及高斯控制参数。

![Architecture components](../../docs/autoresearch/omnire_final40k_20261209/architecture.svg)

固定物理机位完成378个测试视图，其中横移198图；三前视、六时刻、±0.1/0.25/0.5/1/2米。另有原机位与+1米两条199帧/10Hz路径，12个重合帧像素差0。66份前视浮点RGB重组像素差0，22组道路/静态深度P90独立CPU归约差0。真实Chrome1440/780/375的新工作台、视频操作及原工作台新增40K阶段通过。

5K至25K黑斑清理和车辆清晰度提升明显；25K至40K原机位继续改善，前视拟合PSNR30.3505→31.8382dB。两帧汇总道路支撑P90在11个横移点中有8个下降，−1米1.6323→1.4307米、+1米1.1709→1.5118米。raw119正向局部回退保留。近车侧缘拖影和大横移车体碎裂仍明显，建议后续优先检查几何及遮挡贡献，不继续自动追加训练。

配置审计确认trainer逐字段相同，其余模型除SMPL模块外逐字段相同。与合并后的官方配置仅六处差异：数据路径、scene_idx、CPU预加载、关闭SMPL输入、移除SMPLNodes、每5K保存。三摄960×640与全部图拟合沿用官方数据默认；该变体准确名称为OmniRe-noSMPL / 官方扩展训练配置 / scene-065 / 40K。

本地工作台`deliverables/research/OmniRe_lateral_40k_20261209/index.html`。完整权重`D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208/weights/full_040000.pt`，2081105238字节，SHA256 a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911。无损gzip及恢复后原字节分别核验，模型和Adam的223个张量、513575911个浮点标量全部有限。远端根目录`/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208`。原S1与固定参考扩散更新0，用户要求保持开机，电源动作0。

CPU入口`build_lateral40_report.py`、`verify_final40.py`；浏览器入口`validate_final40_browser.py`和`validate_main40.py`。GPU入口沿用既有`render_queries.py`和`render_sequence.py`，数据、源码及环境依赖见weights_and_runtime.json。failure_ledger_delta:none；human_verdict:null。

免责声明：本轮为配置对齐的noSMPL单场景适配，不是完整论文基准复现。新机位没有实拍RGB真值，稀疏深度受覆盖与遮挡影响；原机位PSNR为拟合指标。记录车辆时序的连续相机视频不作为驾驶策略闭环证据。
