# S1 三摄重训 · Waymo scene-065

正式训练从原始点云初始化开始，采用 2K 预热与后续 S1 阶段，累计 10,000 次优化更新。使用原时间划分，三摄共 480 张拟合图和 117 张留出图。阶段图像指标见 [结果摘要](summary.md)。

```mermaid
flowchart LR
  A[三摄实拍 · 标定 · LiDAR] --> B[原始 S1 初始化与训练]
  B --> C[5K / 10K 检查点]
  C --> D[三摄原机位渲染 · 实拍对比]
```

执行合约 SHA-256 `b57dece4558b70bd88785a638c9234df40fa6330d34f791f8ab0decef569f39b`。5K 检查点 SHA-256 `9de87e92a52749f9eef3cd2d4617a07dad438e136d9d0c1e02ad79b20e5f5c66`。10K 检查点 SHA-256 `4ac301f54fa082b0f9974b2c96cb700d4a3c564aa7b8b77e90f5e1a9619b247b`。

复跑时，从合约标识的原始 S1 代码、点云、相机及前视先验缓存建立独立现场，将 `executed/` 中的代码和配置放到对应路径。用 `executed/ops/verify_front3_inputs.py` 复核输入，再运行 `executed/ops/run_front3.py --attempt <新尝试名>`。三摄相机输入与 597 视图校验见 `remote/front3_cpu_inputs.json`。记录中的绝对路径对应原 AutoDL 现场，检查点、数据集、完整训练目录和精选图像保存在各自交付位置。
