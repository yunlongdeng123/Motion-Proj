# Motion-Proj 项目页

[在线查看](https://yunlongdeng123.github.io/Motion-Proj/) · [实验记录与素材校验值](results.json)

首页精选 scene-065 正前视的两段扩散视频。「路口候行」取第 119–150 帧，「驶近路口」取第 004–028 帧。保留前车的画面由 ReCamDriving 生成，移除前车的画面先经 Qwen 分层编辑，再由 ReCamDriving 生成。每组画面以 10 Hz 同步播放，支持并排、滑动对照和逐帧查看。

制动曲线来自独立的三前视配对实验。两组使用相同初始状态，曲线展示后车平面位置差。页面单独列出 StreetWorld Bullet 平地复验结果。

## 本地预览

GitHub Pages 直接发布 `gh-pages` 分支根目录的静态文件。无需构建或运行模型。

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

## 重新生成精选视频

准备好实验清单和相应的 WebP 序列，安装 Python、FFmpeg 和 ffprobe 后执行以下命令。脚本会校验清单和每帧的 SHA-256，合成两段视频，复制首帧封面，并保留配对制动实验的数值。

```powershell
python tools/prepare_assets.py --workspace "/path/to/workspace"
```
