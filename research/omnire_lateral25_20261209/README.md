# OmniRe 25K 横移与40K续训

冻结原配置的完整25K检查点完成198个横移视图，六个时刻、三摄、11个平移量。前视66份浮点场及18张拟合原机位图保留。并行过程中训练从27,714步推进到28,531步，推理进程显存约2.5GiB，训练约9.3GiB。原生完整恢复入口的三摄复核图像素差0。

![Architecture components](../../docs/autoresearch/omnire_lateral25_20261209/architecture.svg)

主训练从完整25K恢复，原进程停在29,343步且25K后未完整保存，4,343步作为必要重放记账。前10步采样和高斯数均与历史相同，下一步浮点差沿用已测原生CUDA变化的记录。40K按原日历继续，完整保存后由恢复控制器调用378同机位渲染、分量、深度及199帧连续路径，另有无损完整检查点压缩控制器。第一次恢复预检的Path/mmap参数问题和第一次独立渲染缺CUDA路径问题均在单独现场保留。

本地工作台为`deliverables/research/OmniRe_lateral_25k_20261208/index.html`，原始包及306项数据在`D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208/lateral25k`。GPU入口`render_lateral_checkpoint.py`只读取权重。CPU入口`build_lateral_report.py`和`verify_lateral_report.py`生成/验证离线对照。远端根目录为`/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208`，查询使用原生帧索引状态。

免责声明：25K为中途权重，OmniRe使用全部199时刻/597图拟合，历史S1三摄使用140拟合时刻。原生帧索引与历史曝光时序存在差别，深度比较限共同稀疏支持域，人工verdict保持空。
