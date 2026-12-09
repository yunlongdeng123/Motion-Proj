"""Explicit report/media/source publication; never packages weights, runs or raw tensors."""
from pathlib import Path
import hashlib,json,zipfile
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
REPORT=WORK/'deliverables/research/ReCamDriving_scene065_key40_20261209'
MEDIA=Path('D:/worldsim_artifacts/ReCamDriving_scene065_key40_20261209/media')
def main():
 base='deliverables/research/ReCamDriving_scene065_key40_20261209/'
 files=[(p,base+p.name) for p in REPORT.iterdir() if p.is_file() and p.suffix in ['.html','.json']]
 for d in ['cases','temporal_verified']:
  files.extend((p,base+'assets/'+p.relative_to(MEDIA).as_posix()) for p in (MEDIA/d).rglob('*') if p.is_file())
 for n in ['review_index.json','manifest.json','input_pixel_provenance.json','scientific_review.json']:
  files.append((MEDIA/n,base+'assets/'+n))
 codebase='research/novel_view_video_priors_gpu_20261209/'
 for n in ['build_gpu_review_report.py','record_scientific_review.py','review_temporal_ffmpeg.py','validate_gpu_review_report.py','package_final_gpu_report.py']:
  files.append((HERE/n,codebase+'ops/'+n))
 rows=[]
 for p,name in files:
  assert p.suffix in ['.html','.json','.jpg','.mp4','.py'] and p.stat().st_size<50000000
  rows.append(dict(path=name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 package=MEDIA.parent/'final_review_report.zip'
 with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p,name in files:z.write(p,name)
  z.writestr('report_manifest.json',json.dumps(rows,indent=2)+'\n')
 proof=dict(status='FINAL_REPORT_MEDIA_ONLY',files=len(rows),bytes=package.stat().st_size,sha256=hashlib.sha256(package.read_bytes()).hexdigest(),weights_or_raw_arrays=False)
 (HERE/'final_report_publication.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
if __name__=='__main__':main()
