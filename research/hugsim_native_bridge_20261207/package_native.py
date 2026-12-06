"""Freeze a self-contained evidence/workbench payload after all native GPU work."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parent


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    assert json.loads((ROOT/'control_diagnostic_state.json').read_text())['status']=='GPU_COMPLETE'
    assert json.loads((ROOT/'perception_state.json').read_text())['status']=='GPU_COMPLETE'
    for script in ['analyse_native.py','audit_native_contacts.py','export_native_viewer.py','plot_native.py']:
        subprocess.run([sys.executable,str(ROOT/script)],check=True)
    out=ROOT/'publication';out.mkdir(exist_ok=True);payload=out/('payload_'+str(time.time_ns()));payload.mkdir()
    def add(source,name=None):
        source=Path(source);relative=Path(name) if name else source.relative_to(ROOT);target=payload/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for source in ROOT.glob('*.py'):add(source,'source/'+source.name)
    if (ROOT/'README.md').exists():add(ROOT/'README.md','source/README.md')
    for directory in ['viewer_data','control','official_client','queue','executed']:
        for source in (ROOT/directory).rglob('*'):
            if source.is_file() and source.suffix not in ['.pyc']:add(source)
    for name in ['official_source_manifest.json','client_source_audit.json','trajdata_source.json','scene065_adapter_contract.json','native_analysis.json','native_control_audit.json','contact_source_audit.json','bridge_wiring_pass.json','bridge_formal_summary.json','bridge_state.json','control_diagnostic_summary.json','control_diagnostic_state.json','perception_recovery_summary.json','perception_state.json','s1_service_ready.json','s1_service_progress.json','assets/download_receipt.json','PROJECT.json','constraints.txt']:
        if (ROOT/name).exists():add(ROOT/name)
    for source in (ROOT/'vendor/HUGSIM').rglob('*'):
        if source.is_file() and source.suffix!='.pyc':add(source)
    provenance=json.loads((ROOT/'viewer_data/provenance.json').read_text())
    for item in provenance:
        episode=Path(item['source']);run=episode.parents[1]
        for name in ['complete.json','launch.json','execution_manifest.json','base.yaml','native.log']:
            if (run/name).exists():add(run/name)
        for name in ['data.pkl','infos.pkl','eval.json','video.mp4','output.txt','perception_recovery_receipt.json']:
            if (episode/name).exists():add(episode/name)
        for directory in ['trace','policy','policy_recovered']:
            for source in (episode/directory).glob('*'):
                if source.is_file():add(source)
    for source in (ROOT/'replays').rglob('*'):
        if source.is_file() and source.suffix in ['.json','.log']:add(source)
    for service in (ROOT/'services').iterdir():
        for name in ['scene_runtime.json','runtime/restore_receipt.json']:
            if (service/name).exists():add(service/name)
    (payload/'environment_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    episodes=[json.loads(p.read_text()) for p in (ROOT/'experiments').glob('*/complete.json')]
    replays=[json.loads(p.read_text()) for p in (ROOT/'replays').rglob('complete.json')]
    ledger=dict(original_episode_forwards=sum(p['policy_forwards'] for p in episodes),replay_forwards=sum(p['forwards'] for p in replays),episode_count=len(episodes),replay_process_count=len(replays),
        failed_perception_replay_after_one_real_forward=1,
        total_received_neural_forwards=sum(p['policy_forwards'] for p in episodes)+sum(p['forwards'] for p in replays)+1,
        scene_training_updates=0,diffusion_forwards=0,method='one real UniAD response per decision; engineering, cold replays and perception replays included; simulator restore adds rendering only')
    (payload/'inference_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    assets={}
    for source in [ROOT/'assets/official_scenes/scene-0383/scene.pth',ROOT/'assets/bridge_scenes/scene-065/scene.pth',
                   ROOT.parent/'closed_loop_hugsim_20261203/weights/uniad_base_e2e_inference.pt',ROOT.parent/'shadow_takeover_20261201/runs/S1/complete_010000.pt']:
        assets[str(source.resolve())]=dict(bytes=source.stat().st_size,sha256=digest(source))
    (payload/'model_asset_manifest.json').write_text(json.dumps(assets,indent=2)+'\n')
    manifest={p.relative_to(payload).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(payload.rglob('*')) if p.is_file()}
    (payload/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=out/'native_results.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for source in sorted(payload.rglob('*')):
            if source.is_file():tar.add(source,arcname=source.relative_to(payload),recursive=False)
    receipt=dict(status='FROZEN',archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,manifest_files=len(manifest),payload=str(payload),frozen_unix=time.time())
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
