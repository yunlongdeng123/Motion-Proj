"""仅整理当前已验收CPU资产到隔离Git副本；不运行训练。"""
from pathlib import Path
import json,shutil
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
def main():
    git=ROOT/'source_git';code=git/'research/omnire_scene065_pre_gpu_20261208';evidence=git/'docs/autoresearch/omnire_scene065_pre_gpu_20261208'
    code.mkdir(parents=True,exist_ok=True);evidence.mkdir(parents=True,exist_ok=True)
    assert json.loads((ROOT/'cpu_data_audit.json').read_text())['status']=='CPU_DATA_FORMAT_AND_IDENTITY_PASSED'
    assert json.loads((ROOT/'cpu_loader_audit.json').read_text())['status']=='OFFICIAL_CPU_PIXEL_AND_LIDAR_LOADERS_PASSED'
    shutil.copy2(ROOT/'publication/README.md',code/'README.md')
    shutil.copytree(ROOT/'ops',code/'ops',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'configs',code/'configs',dirs_exist_ok=True)
    files=['contract.json','query_packets.json','cpu_data_audit.json','cpu_contract_audit.json','cpu_loader_audit.json',
        'environment_cpu.json','reference_audit.json','data_ready.json']
    for name in files:shutil.copy2(ROOT/name,evidence/name)
    for name in ['cpu_recovery_v2.json','requirements_frozen.txt','cpu_resource_adjustment.json','cached_frame_audit.json']:
        shutil.copy2(ROOT/'records'/name,evidence/name)
    status='''# 当前研究状态

2026-12-08 · OmniRe 同场景拖影对照 CPU 准备完成；按用户本轮要求停在开卡前。

唯一任务 `OMNIRE-SCENE065-CPU-20261208 / cpu_prepare`。锁定当前 scene-065 的原始 validation 日志 `15021599536622641101_556_150_576_150`，完成官方格式199帧、995源图、199份首回波LiDAR、动态掩码/实例和三前视597天空掩码。官方Pixel/LiDAR三帧CPU加载、全量格式与身份、378视图/29106条实际查询射线通过。HorizonForge视频原帧0/40/80与本日志缩放图匹配，原片90帧、成片81帧分开记录。

官方DriveStudio固定e59bda4，准备原生扩展40K配置与明确标注的OmniRe-noSMPL分支，完整人体分支等待真实SMPL模板及拟合输入。训练循环索引0…40000，共40001更新；5K中途检查与完整基线分阶段恢复，正式学习率与日历保持官方合同。CUDA编译及完整训练图仍进入开卡阶段。

官方入口模型独存的恢复不足以保证连续训练，新增完整Adam/GradScaler/增密统计/误差缓存/RNG侧车，Windows和Linux小图下一步恢复差0。GPU入口需≥600秒真实场景smoke、独立进程完整状态冷恢复、下一步更新与原生新视角渲染通过后才允许正式训练。四项诊断入口已组装，未注册自动启动控制器。

[代码、组件图与执行](../research/omnire_scene065_pre_gpu_20261208/README.md) · [合同](autoresearch/omnire_scene065_pre_gpu_20261208/contract.json) · [CPU证据](autoresearch/omnire_scene065_pre_gpu_20261208/cpu_data_audit.json)。本地深色工作台deliverables/research/OmniRe_scene065_pre_gpu_20261208。

原S1与固定参考扩散未改动，本轮训练/GPU渲染/扩散均0。CPU模式实例保持开机，电源动作0。failure_ledger_refs:S1-FULL-F01；failure_ledger_delta:none；human_verdict:null。

免责声明：尚无本轮OmniRe权重或GPU渲染，不能判定其拖影是否解决。HorizonForge展示包含视频扩散，所供材料没有独立原始OmniRe视频及精确编辑机位；noSMPL为明确标注的可用输入分支。CPU小图与语法检查不能代替原生CUDA验收，全部597图拟合指标不与既有留出集混合排名。
'''
    (git/'docs/RESEARCH_STATUS.md').write_text(status)
    index=git/'docs/EXPERIMENTS.md';text=index.read_text();line='| OMNIRE-SCENE065-CPU-20261208 / cpu_prepare | 同日志199帧官方格式、三摄597图、378同位姿查询；CPU格式/实际源加载/射线/小图完整恢复通过，GPU训练渲染0，CUDA与SMPL输入边界单列 | [执行与组件图](../research/omnire_scene065_pre_gpu_20261208/README.md)、[合同](autoresearch/omnire_scene065_pre_gpu_20261208/contract.json) |\n'
    marker='|---|---|---|\n';assert marker in text
    if 'OMNIRE-SCENE065-CPU-20261208' not in text:index.write_text(text.replace(marker,marker+line,1))
    for parent in [code,evidence]:
        for p in parent.rglob('*'):
            if p.is_file() and p.suffix in ['.py','.sh','.md','.json','.yaml','.txt']:
                p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n').rstrip(b'\n')+b'\n')
    print('ISOLATED_GIT_CPU_PUBLICATION_READY')
if __name__=='__main__':main()
