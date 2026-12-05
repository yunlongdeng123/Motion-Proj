"""Hidden local mirror: immutable delta packages, final model fetch and Git ack."""
import hashlib,json,os,shutil,subprocess,tarfile,time,traceback
from pathlib import Path
LOCAL=Path(__file__).resolve().parent
REPORT=LOCAL.parents[1]/'deliverables/research/hugsim_alignment_20261206'
REMOTE='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206'
PY=REMOTE+'/env/bin/python'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8');tmp.replace(p)
def remote_json(path):return json.loads(subprocess.check_output(['ssh','-o','ConnectTimeout=20','wm-vgpu-1011','cat',REMOTE+'/'+path],text=True,timeout=40))

def main():
    REPORT.mkdir(parents=True,exist_ok=True);cache=LOCAL/'delta_transfer';cache.mkdir(exist_ok=True);write(LOCAL/'observer.json',dict(pid=os.getpid(),script=__file__,power_policy='KEEP_ON',started=time.time()))
    while True:
        try:
            old=json.loads((REPORT/'manifest.json').read_text(encoding='utf-8')) if (REPORT/'manifest.json').exists() else {};client={k:v['sha256'] for k,v in old.items() if (REPORT/k).exists() and sha(REPORT/k)==v['sha256']}
            result=subprocess.run(['ssh','-o','ConnectTimeout=20','wm-vgpu-1011',PY,REMOTE+'/code/build_report_delta.py'],input=json.dumps(dict(manifest=client)),text=True,capture_output=True,timeout=120,check=True);meta=json.loads(result.stdout);package=cache/(meta['sha256']+'.tar.gz')
            subprocess.run(['scp','-q','wm-vgpu-1011:'+meta['path'],str(package)],check=True,timeout=900);assert sha(package)==meta['sha256'];version=cache/meta['sha256'];version.mkdir(exist_ok=True)
            with tarfile.open(package,'r:gz') as tar:
                for item in tar.getmembers():
                    assert item.isfile();target=(version/item.name).resolve();target.relative_to(version.resolve());target.parent.mkdir(parents=True,exist_ok=True)
                    with tar.extractfile(item) as source,target.open('wb') as dest:shutil.copyfileobj(source,dest)
            manifest=json.loads((version/'manifest.json').read_text(encoding='utf-8'))
            for p in version.rglob('*'):
                if p.is_file() and p.name!='manifest.json':
                    relative=str(p.relative_to(version)).replace('\\','/');assert sha(p)==manifest[relative]['sha256'];target=(REPORT/relative).resolve();target.relative_to(REPORT.resolve());target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            for relative,value in manifest.items():
                p=(REPORT/relative).resolve();p.relative_to(REPORT.resolve());assert p.stat().st_size==value['bytes'] and sha(p)==value['sha256'],relative
            shutil.copy2(version/'manifest.json',REPORT/'manifest.json');verification=dict(status='VERIFIED',remote_package=meta,local_package_sha256=meta['sha256'],manifest_files=len(manifest),queue_status=meta['queue_status'],observer_pid=os.getpid(),verified_unix=time.time(),power_policy='KEEP_ON',report=str(REPORT/'index.html'));write(LOCAL/'latest_verified.json',verification);write(REPORT/'WORKING_STATE.json',verification);print('DELTA_VERIFIED',meta['files_changed'],meta['bytes'],meta['queue_status'],flush=True)
            if meta['status']=='FINAL':
                git=remote_json('queue/git_final_verified.json');assert git.get('final') and git.get('remote_ref_verified');inventory=remote_json('queue/restore_assets.json');write(LOCAL/'restore_assets.json',inventory)
                for item in inventory['items']:
                    target=(LOCAL/'restore_assets'/item['relative']).resolve();target.relative_to((LOCAL/'restore_assets').resolve());target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists() or sha(target)!=item['sha256']:
                        tmp=target.with_name(target.name+'.download');subprocess.run(['scp','-q','wm-vgpu-1011:'+REMOTE+'/'+item['relative'],str(tmp)],check=True,timeout=1800);assert sha(tmp)==item['sha256'];tmp.replace(target)
                closure=dict(git=git,restore_assets=len(inventory['items']),bytes=inventory['bytes'],verified_unix=time.time(),power_policy='KEEP_ON');write(LOCAL/'remote_finalized.json',closure);verification['closure']=closure;write(REPORT/'delivery.json',verification);subprocess.run(['scp','-q',str(REPORT/'delivery.json'),'wm-vgpu-1011:'+REMOTE+'/queue/local_delivery_ack.json'],check=True,timeout=60);ack=subprocess.check_output(['ssh','wm-vgpu-1011','sha256sum',REMOTE+'/queue/local_delivery_ack.json'],text=True,timeout=30).split()[0];assert ack==sha(REPORT/'delivery.json');write(LOCAL/'delivery_complete.json',dict(verification,ack_sha256=ack,remote_ack_verified=True));return
            time.sleep(60)
        except Exception:
            write(LOCAL/'observer_error.json',dict(traceback=traceback.format_exc(),time=time.time()));print(traceback.format_exc(),flush=True);time.sleep(30)
if __name__=='__main__':main()
