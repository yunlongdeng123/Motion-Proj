# Motion-Proj 展示页

面向闭环自动驾驶仿真的物理一致性可编辑三维世界模型。

- 线上地址：https://yunlongdeng123.github.io/Motion-Proj/
- 发布方式：GitHub Pages，`gh-pages` 分支根目录。
- 静态 HTML / CSS / JavaScript，无构建依赖，无远端模型调用。
- 展示三前视 ReCam 视频修复与拼接对照、研究架构、HUGSIM 同状态渲染、固定参考实例编辑、三前视制动反馈实验和 LTF 回放。
- 展示图像直接取自已完成实验；版本、样本、指标与代码来源见 [results.json](results.json)。

以下命令更新早期图像对照和 LTF 回放，保留后续研究的统计结果。

```powershell
python tools/prepare_assets.py --workspace "/path/to/workspace"
python -m http.server 8765 --bind 127.0.0.1
```

前视对照沿用早期 S1，侧视对照使用三前视新增 5K 模型。LTF 回放来自独立的三摄外观与局部编辑实验。ReCam 视频实验使用训练 35,000 步的场景模型，三前视保留前车，正前视另有移除前车的版本。
