"""CPU closeout after the real GPU queue; KEEP_ON, selected media only."""
from pathlib import Path
import hashlib,json,subprocess,time,zipfile
ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
def write(x):
 x.update(keep_on=True,power_actions=0,updated_unix=time.time());p=ROOT/'gpu_delivery_state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def main():
 write(dict(phase='WAIT_REAL_GPU_QUEUE'))
 while True:
  state=json.loads((ROOT/'gpu_state.json').read_text())
  assert not state['phase'].startswith('FAILED'),state
  if state['phase']=='GPU_COMPARISON_COMPLETE':break
  p=Path('/proc/1719/stat');assert p.exists() and p.read_text().split()[2]!='Z','GPU queue exited before final state'
  time.sleep(20)
 write(dict(phase='BUILD_CPU_REVIEW'))
 subprocess.run([str(ROOT/'env/bin/python'),str(ROOT/'ops/gpu_make_review.py')],check=True,timeout=600)
 folder=ROOT/'reports/gpu_review';manifest=json.loads((folder/'manifest.json').read_text())
 for row in manifest['files']:assert sha(folder/row['path'])==row['sha256']
 archive=ROOT/'reports/gpu_review_selected_media.zip'
 with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p in sorted(folder.rglob('*')):
   if p.is_file():
    assert p.suffix in ['.jpg','.mp4','.json'] and p.stat().st_size<50000000
    z.write(p,p.relative_to(folder).as_posix())
 receipt=dict(phase='SELECTED_MEDIA_READY',archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
              files=len(manifest['files'])+1,formal_cases=4,evaluation_frames=160,scientific_review='PENDING',weights_or_arrays_exported=False)
 assert receipt['bytes']<200000000
 write(receipt)
if __name__=='__main__':
 try:main()
 except Exception as e:write(dict(phase='FAILED_PRESERVE_LOGS',error=str(e)));raise
