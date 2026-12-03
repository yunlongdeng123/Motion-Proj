# 复现与发布验证

## CPU probe

在 `v9` checkout 根目录运行，输入、环境和输出均放到仓库外。CPU 入口只需要 NumPy、SciPy、Pillow；不需要安装根项目的旧 GPU 训练依赖。

```bash
python -m venv ../worldsim-v9-cpu
# Linux/macOS：source ../worldsim-v9-cpu/bin/activate
# Windows PowerShell：../worldsim-v9-cpu/Scripts/Activate.ps1
python -m pip install -r requirements/worldsim_v9_cpu.txt
python -m motion_proj.worldsim_v9 --help
```

将 [ASSETS.json](ASSETS.json) 对应的已有归档解压到仓库外，例如 `../worldsim-v9-data/`。该目录应直接包含 `inputs/manifest.json`。首次复现生成全部六个 CPU 变体：

```bash
python -m motion_proj.worldsim_v9 \
  --inputs ../worldsim-v9-data/inputs \
  --output ../worldsim-v9-replay \
  --evaluate
```

PowerShell 可将上述命令写为单行。`--evaluate` 额外读实拍 RGB 和清晰可见掩码进行评价；省略它可单独运行方法。`--link-inputs` 可减少同盘复制量，须保持冻结输入只读。

输出包括 `variants/{local8,local16,temporal,guarded,repair,luma}/帧号/`，每帧有静态图、保留 A9 联合图、移除 A9 图、A20 RGBA 及掩码。`evidence/frame_audits.json` 给出保护检查；评价输出为 `metrics/per_frame.json`、`adjacent_pairs.json`、`summary.json`。

代码固定原 S1 尺寸、帧号、道路域和已登记阈值，输入定义见 [INPUT_CONTRACT](INPUT_CONTRACT.md)。9 帧等子集可用于接线检查，校准与评价划分只取原协议交集。缺邻帧时减少供体，不跨缺口借帧；缺少有效评价样本时不自动选择候选。

历史归档 `metrics/summary.json` 的早期数值选择可能写 `temporal`，最终 `publication.json` 选择为 `repair`：数值选择后的全帧复核发现宽弱紫色残影回归。本版本保留早期候选与原图，自动晋升仅允许具备完整来源及弱色晕保护的 `repair/luma`。完整 57 帧校准中二者中位数相同，保持 `repair`；子集选择不覆盖完整 57 帧结论。

## 同帧双层 Qwen 编辑

以下为已有 GPU 推理入口的显式路径封装。准备独立 Qwen 环境，实际运行环境和模型 revision 见 [QWEN_RECIPE.json](QWEN_RECIPE.json)。根项目的 `diffusers==0.31.0` 训练环境保持原有配置；它与这里记录的 Qwen Image 2.1 环境分开使用。

模型收据最少包含 `complete: true`、`repo`、`revision`；提示词 JSON 最少包含 `image_sha256`、`input_prompt`、`rewritten_prompt`。图像与 PE 提示词收据必须匹配。模型由本地路径加载，脚本不下载模型。

```bash
python scripts/worldsim_v9/qwen_static.py \
  --model /data/models/Qwen-Image-2.1 \
  --model-receipt /data/models/qwen_download.json \
  --image /data/s1/static/model_inputs/raw166.png \
  --prompt-file /data/s1/static/prompts/raw166/prompt.json \
  --output /data/s1/static/edited/raw166.png \
  --seed 42 --resident-denoise

python scripts/worldsim_v9/qwen_a20.py \
  --model /data/models/Qwen-Image-2.1 \
  --model-receipt /data/models/qwen_download.json \
  --image /data/s1/a20/model_inputs/raw166.png \
  --prompt-file /data/s1/a20/prompts/raw166/prompt.json \
  --output /data/s1/a20/edited/raw166.png \
  --seed 42 --resident-denoise
```

静态输入为同帧独立静态层；A20 输入为同帧原生独立 RGBA。原生全透明 A20（raw000）在上游保持为空，raw119 已认可素材直接沿用。A20 脚本检查实际预处理张量四通道，避免丢失 alpha。调度、透明底整理、注册选中和完整来源仍按已有仓库外现场执行；CPU replay 直接读取其冻结选中结果。

## 发布检查

```bash
python -m unittest discover -s tests -p test_worldsim_v9.py -v
git diff --cached --check
```

本次验证环境为 Python 3.11.9、NumPy 2.2.6、SciPy 1.15.3、Pillow 11.3.0。验证结果：

- 7 项数值检查通过，覆盖核心和外部回接、带符号可见权重、透明射线、深度遮挡、供体冲突、有界等 RGB 偏移及来源保护。
- raw166–174 完整连续段 9 帧，6 变体×4 输出字段，共 216 张 PNG；新入口相对已有 57 帧归档的最大像素误差为 0，CPU 构建与评价约 42.33 秒。
- 完整 57 帧输入合同通过；46 个相邻对重算的所有分组指标与原归档完全一致，最终选择为 `repair`，早期诊断候选未晋升。
- CPU 导入与命令帮助通过，未导入 torch、diffusers、transformers。
- Qwen 两个脚本做语法检查，采样与 RGBA 检查沿用已运行源代码；本次发布新增 GPU 推理和训练均为 0。

完整资产约 497 MiB，不随 Git 提交。归档文件名、大小、已有 SHA 和原工作区相对位置记录在 [ASSETS.json](ASSETS.json)；该索引用于定位已有本地资产，尚无公开结果下载 URL。

免责声明：本次发布验证覆盖 CPU 方法与既有结果等价性；未在新机器重建 Qwen GPU 环境或重新运行扩散。原生渲染器、检查点、模型权重及全部结果仍依赖仓库外已归档现场。
