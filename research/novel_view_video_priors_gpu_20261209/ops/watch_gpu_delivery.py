"""Local long-job watcher: explicit selected-media allowlist; no remote weights/runs."""
from pathlib import Path
import datetime,hashlib,html,json,subprocess,sys,time,zipfile
HERE=Path(__file__).resolve().parent
MEDIA=Path('D:/worldsim_artifacts/ReCamDriving_scene065_key40_20261209/media')
REPORT=HERE.parents[1]/'deliverables/research/ReCamDriving_scene065_key40_20261209'
REMOTE='/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209'
QUERY='''from pathlib import Path
import json,subprocess
r=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
state=json.loads((r/'gpu_state.json').read_text());delivery=json.loads((r/'gpu_delivery_state.json').read_text()) if (r/'gpu_delivery_state.json').exists() else {}
case=state.get('case','');p=r/'runs'/case/'progress.json';progress=json.loads(p.read_text()) if p.exists() else {}
if 'calls' in progress:progress['calls']=progress['calls'][-2:]
print(json.dumps(dict(queue=state,delivery=delivery,progress=progress,gpu=subprocess.getoutput('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'))))
'''
def build():
 subprocess.run([sys.executable,str(HERE/'build_gpu_review_report.py')],check=True,stdout=subprocess.DEVNULL)
def pending(data):
 build();path=REPORT/'index.html';body=path.read_text(encoding='utf-8')
 queue=data.get('queue',{});progress=data.get('progress',{});step=progress.get('steps_done',0)
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S UTC+8')
 message=f"{queue.get('phase','连接中')} · {queue.get('case','')} · {step}/50步 · {data.get('gpu','')}"
 card='<div class="card" style="margin-top:16px"><strong>实时执行状态</strong><p>'+html.escape(message)+'</p><p class="muted small">更新 '+now+' · 原生每片约26分钟；工程冷恢复通过后再进入4个正式偏移。实例保持开机。</p></div>'
 body=body.replace('<h2>输入、生成与独立核对</h2>',card+'<h2>输入、生成与独立核对</h2>')
 body=body.replace('<meta name="viewport"','<meta http-equiv="refresh" content="30"><meta name="viewport"',1)
 path.write_text(body,encoding='utf-8')
def main():
 MEDIA.mkdir(parents=True,exist_ok=True);failures=0
 while True:
  try:
   q=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','wm-vgpu-1011','python3','-'],input=QUERY,text=True,capture_output=True,timeout=35,check=True)
   data=json.loads(q.stdout);failures=0
   (MEDIA.parent/'watch_status.json').write_text(json.dumps(data,indent=2)+'\n')
   stage=data['delivery'].get('phase','')
   if stage=='SELECTED_MEDIA_READY':
    info=data['delivery'];assert info['archive']==REMOTE+'/reports/gpu_review_selected_media.zip' and info['bytes']<200000000
    archive=MEDIA.parent/'gpu_review_selected_media.zip'
    subprocess.run(['scp','-q','wm-vgpu-1011:'+info['archive'],str(archive)],check=True,timeout=600)
    assert archive.stat().st_size==info['bytes'] and hashlib.sha256(archive.read_bytes()).hexdigest()==info['sha256']
    with zipfile.ZipFile(archive) as z:
     for row in z.infolist():
      p=(MEDIA/row.filename).resolve();assert p.is_relative_to(MEDIA.resolve()) and p.suffix in ['.jpg','.mp4','.json'] and row.file_size<50000000
      p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(row.filename))
    manifest=json.loads((MEDIA/'manifest.json').read_text())
    for row in manifest['files']:assert hashlib.sha256((MEDIA/row['path']).read_bytes()).hexdigest()==row['sha256']
    build()
    subprocess.run([sys.executable,str(HERE/'validate_gpu_review_report.py')],check=True,timeout=150)
    (REPORT/'delivery_receipt.json').write_text(json.dumps(dict(status='SELECTED_MEDIA_DELIVERED_SHA_AND_BROWSER_PASSED',remote=info,local_media=str(MEDIA),weights_fetched=False,scientific_review='PENDING'),indent=2)+'\n')
    print('LIGHT_DELIVERY_COMPLETE',flush=True);return
   pending(data)
   if stage.startswith('FAILED') or data['queue']['phase'].startswith('FAILED'):
    print('REMOTE_QUEUE_FAILED_PRESERVED',json.dumps(data),flush=True);return
  except Exception as e:
   failures+=1;print('WATCH_RETRY',failures,str(e),flush=True)
  time.sleep(30)
if __name__=='__main__':main()
