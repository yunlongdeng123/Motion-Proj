"""Explicit allowlist: small receipts and selected media; no weights/runs/raw arrays."""
from pathlib import Path
import base64
import hashlib
import json
import subprocess

HERE=Path(__file__).resolve().parent
MEDIA=Path('D:/worldsim_artifacts/NovelView_video_priors_cpu_20261209/media')
ROOT='/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209'


def main():
    small=['source_revisions.json','scene_cpu_ready.json','inputs_cpu_audit.json','geometry_probes_cpu.json',
           'provisioning_state.json','runtime_ready.json','strict_cpu_weight_load.json','runtime_mirror_switch.json',
           'mirror_probe.json','native_preprocess_cpu.json','memory_bounds_cpu.json','final_cpu_status.json']
    files=[dict(source='checks/'+n,destination=str(HERE/'evidence'/n),max_bytes=300000) for n in small]
    files += [dict(source='checks/official_cpu_tests.log',destination=str(HERE/'evidence/official_cpu_tests.log'),max_bytes=100000)]
    for source,name in [('reports/input_previews/119_track_catalog.png','119_track_catalog.png'),
                        ('reports/input_previews/lidar_geometry_probes.jpg','lidar_geometry_probes.jpg'),
                        ('prepared/source_videos/key104_143.mp4','source_key40.mp4')]:
        files.append(dict(source=source,destination=str(MEDIA/name),max_bytes=15000000))
    code='''from pathlib import Path
import base64,hashlib,json
r=Path(ROOT_STRING).resolve();result=[]
for row in FILES:
 p=(r/row['source']).resolve();assert p.is_relative_to(r)
 assert not any(x in p.parts for x in ['weights','runs']) and p.suffix in ['.json','.log','.png','.jpg','.mp4']
 if not p.exists():result.append(dict(source=row['source'],missing=True));continue
 assert p.stat().st_size<=row['max_bytes']
 data=p.read_bytes();result.append(dict(source=row['source'],sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),base64=base64.b64encode(data).decode('ascii')))
print(json.dumps(result))
'''.replace('ROOT_STRING',repr(ROOT)).replace('FILES',repr(files))
    q=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','wm-vgpu-1011','python3','-'],input=code,
                     text=True,capture_output=True,timeout=150,check=True)
    rows=json.loads(q.stdout);receipt=[]
    for spec,row in zip(files,rows):
        if row.get('missing'):receipt.append(row);continue
        data=base64.b64decode(row.pop('base64'))
        assert hashlib.sha256(data).hexdigest()==row['sha256']
        target=Path(spec['destination']);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        receipt.append(dict(**row,local=str(target)))
    (HERE/'light_retrieval_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps([dict(source=x['source'],bytes=x.get('bytes'),missing=x.get('missing',False)) for x in receipt]))


if __name__=='__main__':main()
