# v9：分层扩散编辑与局部时序回接

代码基线：`research/worldsim-v8.2-drivingeditor-v44` 的 `b281da048d86ac4a0a932cb91e243ae1752f05fb`。

| 内容 | 入口 |
|---|---|
| 组件、保护区域与合成公式 | [METHOD](METHOD.md) |
| 冻结 57 帧结果与失败对照 | [RESULTS](RESULTS.md) |
| CPU 命令、Qwen 环境与发布验证 | [REPRODUCE](REPRODUCE.md) |
| 图像、几何与来源字段 | [INPUT_CONTRACT](INPUT_CONTRACT.md) |
| 仓库外资产定位 | [ASSETS.json](ASSETS.json) |
| 实际 Qwen 推理配方 | [QWEN_RECIPE.json](QWEN_RECIPE.json) |
| 固定提示词、共享外观与因果历史 A–D 入口 | [REFERENCE_PROBE](REFERENCE_PROBE.md) |
| CPU 算法及命令入口 | [worldsim_v9](../../motion_proj/worldsim_v9/) |
| 同帧独立层扩散入口 | [qwen_static.py](../../scripts/worldsim_v9/qwen_static.py)、[qwen_a20.py](../../scripts/worldsim_v9/qwen_a20.py) |

该版本发布已执行的逐帧双层编辑接口和冻结 57 帧 CPU probe。训练器继承基线分支；本次新增代码集中于层编辑后的区域保护、运动补偿、亮度一致性和原生可见权重回接。
