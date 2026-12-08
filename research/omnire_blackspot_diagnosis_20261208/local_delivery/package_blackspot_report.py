"""Snapshot only the independent black-spot report; leave shared training UI."""
from pathlib import Path
import hashlib,json,zipfile,shutil
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208')
OUT=BASE/'audit20k';ART=Path('D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208')
(OUT/'checks').mkdir(exist_ok=True)
for width in [1440,780,375]:shutil.copy2(BASE/'checks'/f'audit20k_{width}.png',OUT/'checks'/f'audit20k_{width}.png')
shutil.copy2(BASE/'weights_and_runtime.json',OUT/'weights_and_runtime_at_diagnosis.json')
excluded={'publication_manifest.json','diagnosis_delivery_complete.json','final_keep_on.json'}
files=[f for f in sorted(OUT.rglob('*')) if f.is_file() and f.name not in excluded]
rows=[dict(path=f.relative_to(OUT).as_posix(),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
manifest=OUT/'publication_manifest.json';manifest.write_text(json.dumps(dict(files=rows),indent=2)+'\n')
target=ART/'report_blackspot_diagnosis_20k_r2.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for f in files+[manifest]:z.write(f,f.relative_to(OUT).as_posix())
record=dict(bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),report_files=len(rows),uncompressed_bytes=sum(r['bytes'] for r in rows),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),scope='audit20k only; shared main training UI and state excluded')
target.with_suffix('.zip.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
