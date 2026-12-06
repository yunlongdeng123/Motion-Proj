# Motion-Proj 展示页

面向闭环自动驾驶仿真的物理一致性可编辑三维世界模型。

- 线上地址：https://yunlongdeng123.github.io/Motion-Proj/
- 发布方式：GitHub Pages，`gh-pages` 分支根目录。
- 静态 HTML / CSS / JavaScript，无构建依赖，无远端模型调用。
- 内容：研究架构、HUGSIM 同状态原生渲染对照、固定参考图像域编辑、LTF 已归档真实闭环回放。
- 展示图像直接取自已完成实验；版本、样本、指标与代码来源见 [results.json](results.json)。

在已有完整本地研究工作区重建资产：

```powershell
python tools/prepare_assets.py --workspace C:/Users/dengyunlong/Desktop/worldsim_cursor
python -m http.server 8765 --bind 127.0.0.1
```

原最佳 S1 用于前视对照，三前视新增 5K 用于侧视对照；固定参考 C 用于图像域编辑。驾驶回放来自独立的已归档三摄外观与局部编辑版本，不将图像域结果作为闭环传感器输入。页面仅精选成果，不包含压力测试与失败样例画廊。
