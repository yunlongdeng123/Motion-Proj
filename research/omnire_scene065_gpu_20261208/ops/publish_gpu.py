"""Isolated Git publication of the executed native OmniRe control."""
from pathlib import Path
import json,shutil
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
def main():
    git=ROOT/'source_git';code=git/'research/omnire_scene065_gpu_20261208';evidence=git/'docs/autoresearch/omnire_scene065_gpu_20261208'
    code.mkdir(parents=True,exist_ok=True);evidence.mkdir(parents=True,exist_ok=True)
    final=(ROOT/'renders/40k_native/render_complete.json').exists()
    phase='40K 同位姿渲染已完成，继续交付验收' if final else '正式5K及378同位姿渲染完成，精确接续官方40K中'
    shutil.copytree(ROOT/'ops',code/'ops',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'configs',code/'configs',dirs_exist_ok=True)
    files=['preflight.json','state.json','postprocess_state.json','gpu_smoke_passed.json','camera_geometry_audit.json',
        'sequence_cpu_audit.json','recovery_repair.json','replay_difference_r2.json','native_repeat_processes.json']
    for name in files:
        if (ROOT/name).exists():shutil.copy2(ROOT/name,evidence/name)
    for stage,source in [('5k','5k_native_r2'),('40k','40k_native')]:
        for name in ['render_complete.json','factual_native.json']:
            p=ROOT/'renders'/source/name
            if p.exists():shutil.copy2(p,evidence/(stage+'_'+name))
        p=ROOT/'diagnostics'/stage/'sparse_depth_metrics.json'
        if p.exists():shutil.copy2(p,evidence/(stage+'_sparse_depth_metrics.json'))
    readme=f'''# OmniRe 同场景原生对照

{phase}。任务 `OMNIRE-SCENE065-GPU-20261208`，无编辑、无扩散、无策略更新。

```mermaid
flowchart LR
    A[validation 原始 RGB / LiDAR] --> B[官方格式与标定]
    B --> C[OmniRe 背景 / 车辆 / 天空]
    C --> D[完整权重与恢复状态]
    D --> E[固定 K / 同一物理位姿查询]
    E --> F[RGB / 深度 / 实例 / SH0]
```

DriveStudio固定 `e59bda4fa681f829dbb1d65f0de582b0f633c450`，原日志 `15021599536622641101_556_150_576_150`，199时刻/597三前视图全部拟合。使用官方 `omnire_extended_cam.yaml` 的40K日历与seed0，索引0..40000共40001正式更新。5K为5001更新的中途检查；正式5K完成后从完整Adam、采样器、统计与RNG接续，不加载工程smoke权重。人体模板和拟合输入未提供，明确采用OmniRe-noSMPL，行人使用官方DeformableNodes。

真实场景smoke两段均超过600秒，覆盖增密/裁剪/透明度重置、误差缓存、完整保存/冷加载和渲染入口。原逐位一致的下一步门限失败并保留证据；已加载状态249382218个标量逐位一致。固定真实输入重复原生CUDA更新也有浮点变化；工程准入改为精确状态/RNG/拓扑加64×FP32 epsilon的归一化浮点界限，实测1.894e-6。未修改正式方法、学习率、采样、预算及科学画质判定。

正式入口：`ops/gpu_engine.py formal --output <new-dir> --stop-index 5000`；接续 `formal --resume <full_005000.pt> --output <new-dir>`。同位姿渲染 `ops/render_queries.py --checkpoint <full-state> --output <new-dir>`；CPU深度与分量入口分别为 `ops/measure_depth.py`、`ops/prepare_diagnostics.py`。连续相机路径用 `ops/render_sequence.py`，其原机位与+1m路径均保留199个真实时刻，不是策略闭环。

本地工作台 `deliverables/research/OmniRe_scene065_gpu_20261208/index.html`。完整权重取回D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208。远端现场 `{ROOT}`；数据和官方vendor通过父CPU现场链接保留，详见CPU合同。用户要求实例保持开机，无电源动作。原S1最佳与固定参考扩散未改动。

failure_ledger_refs: S1-FULL-F01；failure_ledger_delta: none；human_verdict: null。

免责声明：S1三摄5K使用140拟合时刻，当前OmniRe拟合199时刻，预算、划分及人体输入不同；同位姿参考不能作等预算算法排名。5K不代表完整40K质量，HorizonForge成片包含扩散，不等于其原始OmniRe本身没有拖影。
'''
    (code/'README.md').write_text(readme)
    (git/'docs/RESEARCH_STATUS.md').write_text(f'''# 当前研究状态

2026-12-08 · {phase}。

唯一任务 `OMNIRE-SCENE065-GPU-20261208`，用户要求直接进行GPU实验并保持远端开机。实际RTX4080 SUPER UUID `GPU-c53e61af-abd6-af9f-0c48-2bfbe5bd6b10`，SSH可达；原生CUDA KNN/光栅器和真实场景smoke已运行。正式5K得到完整权重、378同位姿查询与18个官方训练原机位图。当前沿官方扩展40K合同接续训练，之后同位姿渲染、分量和连续路径导出均有队列入口。

5K中途图在横移±1m仍可见碎裂和天空暗斑；SH0未消除拖影，背景分量有车辆形状污染。观察作为中途诊断保留，等待40K复核；不修改正式模型及数据。原S1及固定参考扩散未训练或更新。

完整状态逐位加载通过；下一步严格逐位门限失败，固定输入原生重复确认CUDA浮点变化，改用精确状态/RNG/拓扑与实测归一化FP32界限单列工程准入。全部失败尝试与额外计算保留，不计为正式40001更新。

[执行和组件图](../research/omnire_scene065_gpu_20261208/README.md) · [GPU证据](autoresearch/omnire_scene065_gpu_20261208/preflight.json)。本地工作台deliverables/research/OmniRe_scene065_gpu_20261208/index.html。当前阶段保留开机，无电源动作。failure_ledger_refs:S1-FULL-F01；failure_ledger_delta:none；human_verdict:null。

免责声明：当前5K为中途权重，noSMPL和不同拟合划分单列，不据此对完整OmniRe方法或HorizonForge原始三维质量作终局判断。
''')
    index=git/'docs/EXPERIMENTS.md';text=index.read_text();marker='|---|---|---|\n';assert marker in text
    line='| OMNIRE-SCENE065-GPU-20261208 | OmniRe-noSMPL原生5K/378同位姿/18训练机位完成，官方40K接续及分量、连续相机路径队列；严格下一步逐位失败与原生FP32重复证据单列 | [执行与组件图](../research/omnire_scene065_gpu_20261208/README.md)、[GPU证据](autoresearch/omnire_scene065_gpu_20261208/preflight.json) |\n'
    if 'OMNIRE-SCENE065-GPU-20261208' not in text:index.write_text(text.replace(marker,marker+line,1))
    for parent in [code,evidence]:
        for p in parent.rglob('*'):
            if p.is_file() and p.suffix in ['.py','.sh','.md','.json','.yaml','.txt']:
                p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n').rstrip(b'\n')+b'\n')
    print('ISOLATED_GPU_PUBLICATION_READY')
if __name__=='__main__':main()
