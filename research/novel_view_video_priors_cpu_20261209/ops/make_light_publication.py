"""Package only selected report media, receipts and small source code for Git."""
from pathlib import Path
import hashlib
import json
import zipfile

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
REPORT=WORK/'deliverables/research/NovelView_video_priors_cpu_20261209'
MEDIA=Path('D:/worldsim_artifacts/NovelView_video_priors_cpu_20261209/media')
DEST=MEDIA.parent/'light_publication.zip'


def main():
    files=[]
    report_base='deliverables/research/NovelView_video_priors_cpu_20261209/'
    for p in REPORT.iterdir():
        if p.is_file():files.append((p,report_base+p.name))
    for p in (REPORT/'evidence').iterdir():
        if p.is_file():files.append((p,report_base+'evidence/'+p.name))
    for name in ['source_key40.mp4','119_track_catalog.png','lidar_geometry_probes.jpg']:
        files.append((MEDIA/name,report_base+'assets/'+name))
    code_base='research/novel_view_video_priors_cpu_20261209/'
    code_names=['prepare_scene_cpu.py','audit_cpu_inputs.py','prepare_geometry_probes.py',
                'render_video_conditions.py','run_recam_keyclip.py','native_preprocess_cpu.py',
                'provision_recam_cpu.py','finalize_cpu_checks.py','verify_runtime_cpu.py',
                'build_cpu_report.py','validate_cpu_report.py','fetch_light_artifacts.py',
                'make_light_publication.py']
    for name in code_names:files.append((HERE/name,code_base+'ops/'+name))
    for name in ['README.md','route_contract.json','light_retrieval_receipt.json']:
        files.append((HERE/name,code_base+name))
    manifest=[]
    for p,name in files:
        assert p.suffix in ['.py','.md','.json','.log','.html','.png','.jpg','.mp4']
        assert not any(x in Path(name).parts for x in ['weights','runs','env','wheelhouse'])
        assert p.stat().st_size<15000000
        data=p.read_bytes();manifest.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    manifest_bytes=(json.dumps(manifest,indent=2)+'\n').encode()
    with zipfile.ZipFile(DEST,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in files:z.write(p,name)
        z.writestr('light_manifest.json',manifest_bytes)
    proof=dict(status='LIGHT_PUBLICATION_ONLY',path=str(DEST),bytes=DEST.stat().st_size,
               sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),files=len(manifest),
               raw_payload_bytes=sum(x['bytes'] for x in manifest),manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
               model_weights_or_full_runs=False)
    (HERE/'light_publication_receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))


if __name__=='__main__':main()
