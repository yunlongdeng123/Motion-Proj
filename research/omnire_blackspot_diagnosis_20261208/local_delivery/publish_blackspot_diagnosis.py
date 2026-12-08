"""Publish diagnostic code in a separate clone, leave resumed training untouched."""
from pathlib import Path
import json,shutil,subprocess,difflib
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');git=ROOT/'blackspot_source_git'
assert subprocess.check_output(['git','-C',str(git),'branch','--show-current']).decode().strip()=='research/omnire-blackspot-diagnosis-20261208'
code=git/'research/omnire_blackspot_diagnosis_20261208';evidence=git/'docs/autoresearch/omnire_blackspot_diagnosis_20261208'
code.mkdir(parents=True,exist_ok=True);evidence.mkdir(parents=True,exist_ok=True)
for name in ['diagnose_black_spots_cpu.py','compare_blackspot_stages_cpu.py','locate_sky_gaussians_cpu.py',
 'audit20k_render.py','audit_resolution.py','official_eval_probe.py','audit_mask_inputs.py','prepare_stock_repro.py','retry_stock_entrypoints.py']:
 (code/'ops').mkdir(exist_ok=True);shutil.copy2(ROOT/'ops'/name,code/'ops'/name)
for name in ['build_audit20k_report.py','validate_audit20k.py','plot_near_sky_gaussians.py','validate_near_sky_3d.py','package_blackspot_report.py','check_affine_initialization.py','chunk_upload.py','publish_blackspot_diagnosis.py']:
 (code/'local_delivery').mkdir(exist_ok=True);shutil.copy2(ROOT/'blackspot_local'/name,code/'local_delivery'/name)
(code/'repro_candidate').mkdir(exist_ok=True)
original=(ROOT/'vendor/drivestudio/models/modules.py').read_text().splitlines(keepends=True)
candidate=(ROOT/'repro_candidate/modules_affine_fix.py').read_text().splitlines(keepends=True)
patch=code/'repro_candidate/affine_gradient.patch'
patch.write_text(''.join(difflib.unified_diff(original,candidate,fromfile='a/models/modules.py',tofile='b/models/modules.py',n=0)))
check=subprocess.run(['git','-C',str(ROOT/'vendor/drivestudio'),'apply','--check','--unidiff-zero',str(patch)],capture_output=True,text=True)
assert check.returncode==0,check.stderr
copied_module=code/'repro_candidate/modules_affine_fix.py'
if copied_module.exists():
 assert copied_module.parent==code/'repro_candidate'
 copied_module.unlink()  # Remove only this publisher's new duplicate; actual candidate remains in runtime and report.
for source,target in [
 ('audit20k/native_views_r2/audit_complete.json','20k_native_audit.json'),
 ('audit20k/resolution_r1/resolution_complete.json','resolution_audit.json'),
 ('audit20k/input_masks/mask_audit.json','input_masks.json'),
 ('audit20k/stage_attribution_cpu_r1/stage_attribution.json','stage_attribution.json'),
 ('audit20k/stage_attribution_cpu_r1/mask_training_evidence.json','mask_training_evidence.json'),
 ('audit20k/near_sky_gaussians_r1/near_sky_geometry.json','near_sky_geometry.json'),
 ('audit20k/user_background_training.json','user_background_training.json'),
 ('audit20k/official_eval_probe_r2/official_eval_complete.json','official_eval_complete.json'),
 ('audit20k/official_eval_probe_r2/renderer_replay.json','official_eval_replay.json'),
 ('repro_prepared/stock_entrypoints_ready.json','stock_entrypoints_ready.json')]:shutil.copy2(ROOT/source,evidence/target)
for name in ['affine_gradient_audit.json','reproduction_plan.json','browser_validation.json','diagnosis_status.json','weights_and_runtime_at_diagnosis.json']:
 shutil.copy2(ROOT/'blackspot_local'/name,evidence/name)
(code/'README.md').write_text('''# OmniRe 天空黑斑诊断

任务记录见[研究状态](../../docs/RESEARCH_STATUS.md)和[证据](../../docs/autoresearch/omnire_blackspot_diagnosis_20261208/stage_attribution.json)。

```mermaid
flowchart LR
    A[固定5K / 20K权重及原机位] --> B[官方模型 / 原版评测]
    B --> C[RGB / 高斯 / 环境图 / 不透明度]
    C --> D[CPU精确合成与误差分解]
    D --> E[背景归属 / 近场几何 / 曝光梯度]
    E --> F[交互三维图 / 隔离复现候选]
```

固定原日志15021599536622641101_556_150_576_150，199时刻/597三前视图，DriveStudio e59bda4fa681f829dbb1d65f0de582b0f633c450，原生960×640。既有noSMPL背景与车辆保持原版。

`ops/diagnose_black_spots_cpu.py`读取既有20K分量；`ops/compare_blackspot_stages_cpu.py`比较5K/20K原机位天空的精确合成、同帧实拍天空替换及高斯层移除诊断；`ops/locate_sky_gaussians_cpu.py`在已保存几何中定位近场背景候选。后两种合成使用实拍天空区域作为诊断参照，不写回场景。

`local_delivery/plot_near_sky_gaussians.py`展示候选三维中心、原尺度和旋转轴。`repro_candidate`只改变Affine初始化，补丁使用零上下文格式，在隔离原版克隆中用`git apply --unidiff-zero <patch>`应用；已对固定原版完成只读apply检查。旧权重会重新载入全零隐藏参数，验证修复时应从新目录和新初始化开始。

官方原机位评测通过do_evaluation与render_images，18张960图，仅将视频保存改成PNG。新候选长跑前需真实GPU短程检查曝光梯度、天空遮挡、模型保存、评价、完整状态冷恢复和下一步入口。原版默认检查点为model-only，完整Adam与RNG由既有完整状态工具另行接入并实测。

工作台：deliverables/research/OmniRe_scene065_gpu_20261208/audit20k/index.html。图像/报告包与5K/25K完整恢复资产位于D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208。数据、CUDA环境及原始浮点分量留在AutoDL；记录路径均为实际执行现场。

免责声明：候选投影不等于逐核可见贡献；曝光故障对训练结果的因果影响及修复画质需新分支验证。noSMPL与不同拟合划分单列，不据当前图像做算法排名。
''')
(git/'docs/RESEARCH_STATUS.md').write_text('''# 当前研究状态

2026-12-09 · OMNIRE-BLACKSPOT-DIAG-20261208完成固定20K黑斑诊断。用户另行安排的原配置25K→40K续训保持运行；本诊断不操作其进程、主训练页面、全局state或资源守护。AutoDL保持开机。

119前视原机位的天空暗化超过实拍20灰阶的像素占比由5K的27.7909%降至20K的0.5649%，散状黑斑显著减轻，侧边暗带仍在。原版18张960图评测复核同样现象；119前视与原生分辨率诊断最大像素差1灰阶，平均8.14e-6灰阶。

精确CPU分量归因定位主要暗化到高斯层：仅替换环境图为实拍天空颜色仍保留黑斑，仅在实拍天空中移除高斯合成后原黑像素不再发黑，但天空偏亮。静态背景解释该天空区域全部可见高斯不透明度，A9贡献为0。5K有效天空高斯期望光学深度中位3.696m，97.23%小于10m；20K同帧有效天空仍为1.867m。已提取1769个近场背景候选及其真实尺度/朝向，提供2D投影与交互3D图。

19500–20500共1001条记录的天空不透明度损失均非零，真实天空/ego掩码复核通过。实际20K曝光模块图像嵌入、隐藏层及末层权重全部为0，仅末层偏置更新，CPU反传确认逐图像梯度为0。隔离候选只零初始化末层，CPU合成机制4次更新与真实场景更新分开，本诊断新增场景训练0。下一步从新初始化验证曝光校正候选，先≥600秒真实GPU smoke与完整恢复，再看固定5K原机位、天空浮点及横移回归；当前原配置续训作为收敛对照保留。

既有训练暂停时旧日志到step29343、完整状态到25K；随后用户独立从25K续训。5K/25K完整状态已取回D盘，SHA及模型/Adam finite检查通过；本诊断不合并用户后续计算账。原S1和固定参考扩散无更新。

[组件与执行](../research/omnire_blackspot_diagnosis_20261208/README.md) · [像素分量](autoresearch/omnire_blackspot_diagnosis_20261208/stage_attribution.json) · [背景几何](autoresearch/omnire_blackspot_diagnosis_20261208/near_sky_geometry.json) · [复现计划](autoresearch/omnire_blackspot_diagnosis_20261208/reproduction_plan.json)。failure_ledger_refs:S1-FULL-F01；failure_ledger_delta:none；human_verdict:null。

免责声明：像素占比来自单个拟合图和明确阈值；实拍天空替换仅作归因，候选中心不等于每个核的真实可见贡献，初始化谱系未追溯。曝光故障与错误几何同时存在，修复后的因果改善仍需GPU对照验证。
''')
index=git/'docs/EXPERIMENTS.md';text=index.read_text();marker='|---|---|---|\n';assert marker in text
line='| OMNIRE-BLACKSPOT-DIAG-20261208 | 天空黑斑分量定位、近场静态背景高斯、曝光死梯度及原版960评测；后台原配置续训独立保留 | [组件与源码](../research/omnire_blackspot_diagnosis_20261208/README.md)、[证据](autoresearch/omnire_blackspot_diagnosis_20261208/stage_attribution.json) |\n'
if 'OMNIRE-BLACKSPOT-DIAG-20261208' not in text:index.write_text(text.replace(marker,marker+line,1))
for root in [code,evidence]:
 for p in root.rglob('*'):
  if p.is_file() and p.suffix in ['.py','.md','.json','.yaml','.patch']:
   p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n').rstrip(b'\n')+b'\n')
print('INDEPENDENT_DIAGNOSIS_PUBLICATION_PREPARED')
