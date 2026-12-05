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

def finish_shutdown(verification):
    power=LOCAL/'power';power.mkdir(exist_ok=True)
    while True:
        run=subprocess.run(['ssh','-o','ConnectTimeout=15','wm-vgpu-1011',PY,REMOTE+'/code/shutdown_guard.py','--prepare'],capture_output=True,text=True,timeout=240,check=True)
        prepared=json.loads(run.stdout);write(power/'latest_prepare.json',prepared)
        if prepared['status']=='INTENT_READY':break
        print('SHUTDOWN_WAIT',prepared.get('errors'),flush=True);time.sleep(15)
    intent=power/'shutdown_intent.json';subprocess.run(['scp','-q','wm-vgpu-1011:'+REMOTE+'/power/shutdown_intent.json',str(intent)],check=True,timeout=60);assert sha(intent)==prepared['sha256']
    value=json.loads(intent.read_text(encoding='utf-8'));ack=power/'local_shutdown_intent_ack.json';write(ack,dict(intent_sha256=sha(intent),boot_id=value['boot_id'],authorization_id=value['authorization_id'],verified_unix=time.time()))
    subprocess.run(['scp','-q',str(ack),'wm-vgpu-1011:'+REMOTE+'/power/local_shutdown_intent_ack.json'],check=True,timeout=60)
    remote_ack=subprocess.check_output(['ssh','wm-vgpu-1011','sha256sum',REMOTE+'/power/local_shutdown_intent_ack.json'],text=True,timeout=30).split()[0];assert remote_ack==sha(ack)
    cmd=['ssh','-o','ConnectTimeout=15','wm-vgpu-1011',PY,REMOTE+'/code/shutdown_guard.py','--execute','--intent-sha',sha(intent)]
    try:execution=subprocess.run(cmd,capture_output=True,text=True,timeout=150)
    except subprocess.TimeoutExpired as e:
        def decoded(x):return x.decode(errors='replace') if isinstance(x,bytes) else x or ''
        execution=subprocess.CompletedProcess(cmd,124,decoded(e.stdout),decoded(e.stderr))
    write(power/'shutdown_execution.json',dict(ssh_exit_code=execution.returncode,stdout=execution.stdout,stderr=execution.stderr,unix=time.time()))
    official_rc=None
    for line in execution.stdout.splitlines():
        try:
            record=json.loads(line)
            if record.get('state')=='OFFICIAL_COMMAND_RETURNED':official_rc=record['returncode']
            if record.get('status')=='WAITING_FOR_DEPENDENCIES':raise RuntimeError('Shutdown recheck blocked: '+str(record['errors']))
        except json.JSONDecodeError:pass
    if official_rc not in [None,0]:raise RuntimeError('Official AutoDL shutdown returned '+str(official_rc))
    checks=[];consecutive=0
    for attempt in range(30):
        test=subprocess.run(['ssh','-o','ConnectTimeout=10','-o','ConnectionAttempts=1','wm-vgpu-1011','true'],capture_output=True,text=True,timeout=20)
        refused=test.returncode!=0 and 'connection refused' in test.stderr.lower();consecutive=consecutive+1 if refused else 0
        checks.append(dict(attempt=attempt+1,unix=time.time(),exit_code=test.returncode,stderr=test.stderr.strip(),refused=refused));write(power/'ssh_checks.json',checks)
        if consecutive==3:break
        if test.returncode==0:
            try:
                state=remote_json('power/shutdown_execution.json');write(power/'shutdown_command_remote.json',state)
                if state.get('state')=='OFFICIAL_COMMAND_RETURNED':official_rc=state['returncode']
                if official_rc not in [None,0]:raise RuntimeError('Official shutdown failed')
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):pass
        time.sleep(10)
    if consecutive!=3:raise RuntimeError('Shutdown not verified by three SSH refusals; inspect power/ssh_checks.json')
    receipt=dict(state='SHUTDOWN_VERIFIED_SSH_REFUSED',official_command_exit_code=official_rc,consecutive_SSH_connection_refusals=3,checks=checks,intent_sha256=sha(intent),intent_ack_sha256=sha(ack),boot_id=value['boot_id'],authorization_id=value['authorization_id'],git_commit=verification['closure']['git']['commit'],delivery_ack_sha256=sha(REPORT/'delivery.json'),power_policy='OFF_AFTER_VERIFIED_DELIVERY',cloud_console_queried=False,verified_unix=time.time())
    write(power/'shutdown_receipt.json',receipt);write(REPORT/'shutdown_receipt.json',receipt);write(LOCAL/'shutdown_complete.json',receipt)
    agents=LOCAL.parents[1]/'AGENTS.md';raw=agents.read_bytes().decode('utf-8');begin='<!-- HUGSIM_ALIGNMENT_CURRENT_BEGIN -->';end='<!-- HUGSIM_ALIGNMENT_CURRENT_END -->';a=raw.index(begin);b=raw.index(end)+len(end);q=json.loads((REPORT/'data.json').read_text(encoding='utf-8'))['queue'];section='''<!-- HUGSIM_ALIGNMENT_CURRENT_BEGIN -->
## 2026-12-06 · HUGSIM 队列交付完成，AutoDL已关机

- 用户最新授权为“能做的全部弄完之后关机”，覆盖旧KEEP_ON安排。独立现场 `/root/autodl-tmp/_wsjob/hugsim_alignment_20261206`；报告 `deliverables/research/hugsim_alignment_20261206/index.html`，科学结果及未通过门限保留，等待用户自行验收。
'''+f"- 最终队列状态 `{q['status']}`，阶段详情见报告 `queue/state.json`。本地结果、恢复资产及原始观测完成SHA验收，最终Git提交 `{receipt['git_commit']}` 已push并独立读取远端ref核验。\n- 关机前核对GPU身份、启动周期、全部活动进程、资源租约与排队任务；双端保存关机意图后执行官方 `bash /usr/bin/shutdown`。SSH连续3次拒绝连接；不冒充云控制台回执。关机回执 `_remote/hugsim_alignment_20261206/power/shutdown_receipt.json`。\n- 原S1最佳基线及全部历史模型、日志和KEEP_ON回执保留，不自动恢复旧控制器。后续需要远端时等待用户开机。\n<!-- HUGSIM_ALIGNMENT_CURRENT_END -->"
    if '\r\n' in raw:section=section.replace('\n','\r\n')
    agents.write_bytes((raw[:a]+section+raw[b:]).encode('utf-8'));print('SHUTDOWN_VERIFIED',flush=True)

def main():
    REPORT.mkdir(parents=True,exist_ok=True);cache=LOCAL/'delta_transfer';cache.mkdir(exist_ok=True);policy=json.loads((LOCAL/'power_policy.json').read_text(encoding='utf-8'))['power_policy'] if (LOCAL/'power_policy.json').exists() else 'KEEP_ON';write(LOCAL/'observer.json',dict(pid=os.getpid(),script=__file__,power_policy=policy,started=time.time()))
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
            shutil.copy2(version/'manifest.json',REPORT/'manifest.json');verification=dict(status='VERIFIED',remote_package=meta,local_package_sha256=meta['sha256'],manifest_files=len(manifest),queue_status=meta['queue_status'],observer_pid=os.getpid(),verified_unix=time.time(),power_policy=meta.get('power_policy','KEEP_ON'),report=str(REPORT/'index.html'));write(LOCAL/'latest_verified.json',verification);write(REPORT/'WORKING_STATE.json',verification);print('DELTA_VERIFIED',meta['files_changed'],meta['bytes'],meta['queue_status'],flush=True)
            if meta['status']=='FINAL':
                git=remote_json('queue/git_final_verified.json');assert git.get('final') and git.get('remote_ref_verified');inventory_file=LOCAL/'restore_assets.json';subprocess.run(['scp','-q','wm-vgpu-1011:'+REMOTE+'/queue/restore_assets.json',str(inventory_file)],check=True,timeout=120);remote_sha=subprocess.check_output(['ssh','wm-vgpu-1011','sha256sum',REMOTE+'/queue/restore_assets.json'],text=True,timeout=30).split()[0];assert sha(inventory_file)==remote_sha;inventory=json.loads(inventory_file.read_text(encoding='utf-8'))
                for item in inventory['items']:
                    target=(LOCAL/'restore_assets'/item['relative']).resolve();target.relative_to((LOCAL/'restore_assets').resolve());target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists() or sha(target)!=item['sha256']:
                        tmp=target.with_name(target.name+'.download');subprocess.run(['scp','-q','wm-vgpu-1011:'+REMOTE+'/'+item['relative'],str(tmp)],check=True,timeout=1800);assert sha(tmp)==item['sha256'];tmp.replace(target)
                closure=dict(git=git,restore_assets=len(inventory['items']),bytes=inventory['bytes'],restore_manifest_sha256=remote_sha,verified_unix=time.time(),power_policy=verification['power_policy']);write(LOCAL/'remote_finalized.json',closure);verification['closure']=closure;write(REPORT/'delivery.json',verification);subprocess.run(['scp','-q',str(REPORT/'delivery.json'),'wm-vgpu-1011:'+REMOTE+'/queue/local_delivery_ack.json'],check=True,timeout=60);ack=subprocess.check_output(['ssh','wm-vgpu-1011','sha256sum',REMOTE+'/queue/local_delivery_ack.json'],text=True,timeout=30).split()[0];assert ack==sha(REPORT/'delivery.json');write(LOCAL/'delivery_complete.json',dict(verification,ack_sha256=ack,remote_ack_verified=True))
                if verification['power_policy']=='SHUTDOWN_AFTER_VERIFIED_DELIVERY':finish_shutdown(verification)
                return
            time.sleep(60)
        except Exception:
            write(LOCAL/'observer_error.json',dict(traceback=traceback.format_exc(),time=time.time()));print(traceback.format_exc(),flush=True);time.sleep(30)
if __name__=='__main__':main()
