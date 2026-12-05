"""Official AutoDL shutdown after verified delivery, with two-sided intent ACK."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path
from align_common import ROOT,write,sha

POLICY='SHUTDOWN_AFTER_VERIFIED_DELIVERY'

def read(p):return json.loads(Path(p).read_text())

def delivery_errors(q,git,ack,inventory,inventory_sha):
    errors=[]
    if not q.get('status','').startswith('COMPLETE') or q.get('phase')!='REMOTE_COMPLETE':errors.append('remote work not complete')
    if q.get('power_policy')!=POLICY:errors.append('queue power policy mismatch')
    if not git.get('final') or not git.get('remote_ref_verified'):errors.append('final Git push unverified')
    if ack.get('remote_package',{}).get('status')!='FINAL':errors.append('local report not final')
    c=ack.get('closure',{})
    if c.get('git',{}).get('commit')!=git.get('commit'):errors.append('local Git receipt mismatch')
    if c.get('restore_assets')!=len(inventory.get('items',[])) or c.get('bytes')!=inventory.get('bytes'):errors.append('local asset inventory mismatch')
    if c.get('restore_manifest_sha256')!=inventory_sha:errors.append('local inventory SHA mismatch')
    if ack.get('power_policy')!=POLICY:errors.append('local power policy mismatch')
    if not inventory.get('items') or not inventory.get('lossless_policy_packets'):errors.append('restore assets missing')
    for key in ['same_scene_formal_72','items2_to5','artifact_closure','git_publish']:
        if q.get('stages',{}).get(key,{}).get('status')!='COMPLETE':errors.append(key+' incomplete')
    return errors

def live_processes():
    ancestors={os.getpid()};pid=os.getppid()
    while pid>1 and pid not in ancestors:
        ancestors.add(pid)
        try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
        except (OSError,ValueError):break
    allowed=['bash /init/boot/boot.sh','/bin/supervisord -c /init/supervisor/supervisor.ini',
             '/root/miniconda3/bin/jupyter-lab --allow-root --config=/init/jupyter/jupyter_config.py',
             '/root/miniconda3/bin/tensorboard --host 0.0.0.0 --port 6007',
             'sshd: /usr/sbin/sshd -D [listener]','proxy -c /init/proxy/',
             'autopanel serve --work-dir=/root/autodl-tmp','tensorboard_data_server/bin/server --logdir=/root/tf-logs']
    rows=[];blockers=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdecimal():continue
        try:
            state=p.joinpath('stat').read_text().split(') ')[1].split()[0]
            command=p.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace').strip()
        except OSError:continue
        pid=int(p.name)
        if state=='Z' or not command:continue
        exempt=pid in ancestors or any(x in command for x in allowed)
        row=dict(pid=pid,state=state,command=command,foundation_or_guard_ancestor=exempt);rows.append(row)
        if not exempt:blockers.append(row)
    return rows,blockers

def queues():
    details={};blocked=[]
    for name,cmd in [('at',['atq']),('tmux',['tmux','list-sessions']),('screen',['screen','-ls']),('cron',['crontab','-l'])]:
        if not shutil.which(cmd[0]):details[name]=dict(available=False);continue
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);text=p.stdout.strip()
        active=bool(text) if name=='at' else (any(x.strip() and not x.lstrip().startswith('#') for x in text.splitlines()) if name=='cron' else p.returncode==0)
        details[name]=dict(available=True,returncode=p.returncode,active=active,stdout=text,stderr=p.stderr.strip())
        if active:blocked.append(name+' queued/session work')
    return details,blocked

def inspect(verify_assets):
    errors=[];audit=dict(unix=time.time(),power_policy=POLICY)
    policy=read(ROOT/'queue/power_policy.json')
    if policy.get('power_policy')!=POLICY or not policy.get('explicit_user_authorization'):errors.append('shutdown not authorized by latest policy')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();host=os.uname().nodename
    gpu=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=20)
    uuids=[x.split(',')[0].strip() for x in gpu.stdout.splitlines() if x.strip()]
    if gpu.returncode or uuids!=policy.get('expected_gpu_uuids'):errors.append('GPU mode or identity mismatch')
    if boot!=policy.get('expected_boot_id') or host!=policy.get('expected_hostname'):errors.append('boot or hostname mismatch')
    audit.update(boot_id=boot,hostname=host,gpu=gpu.stdout.strip())
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],capture_output=True,text=True,timeout=20)
    if apps.returncode or apps.stdout.strip():errors.append('GPU compute process present or query failed')
    audit['compute_apps']=apps.stdout.strip()
    rows,blockers=live_processes();audit.update(processes=rows,active_processes=blockers)
    if blockers:errors.append('live non-foundation processes: '+','.join(str(x['pid']) for x in blockers))
    audit['queues'],pending=queues();errors.extend(pending)
    leases=[]
    for p in ROOT.parent.glob('*/RESOURCE_LEASE.json'):
        try:
            v=read(p);pid=v.get('pid');alive=pid and Path(f'/proc/{pid}').exists();leases.append(dict(path=str(p),active=v.get('active'),pid=pid,alive=bool(alive)))
            if v.get('active') and (alive or (not pid and time.time()-v.get('updated_unix',0)<7200)):errors.append('active resource lease '+str(p))
        except (OSError,ValueError):errors.append('unreadable resource lease '+str(p))
    audit['resource_leases']=leases
    required=['queue/state.json','queue/git_final_verified.json','queue/local_delivery_ack.json','queue/restore_assets.json']
    if not all((ROOT/p).exists() for p in required):errors.append('final closure or local delivery ACK missing')
    else:
        q,git,ack,inv=[read(ROOT/p) for p in required];errors.extend(delivery_errors(q,git,ack,inv,sha(ROOT/'queue/restore_assets.json')))
        audit.update(queue_status=q['status'],git_commit=git.get('commit'),local_delivery_ack_sha256=sha(ROOT/'queue/local_delivery_ack.json'),restore_inventory_sha256=sha(ROOT/'queue/restore_assets.json'))
        package=Path(ack.get('remote_package',{}).get('path','/nonexistent'))
        try:package.resolve().relative_to((ROOT/'report_deltas').resolve())
        except ValueError:errors.append('local report package outside task delta directory')
        else:
            if not package.is_file() or sha(package)!=ack.get('local_package_sha256'):errors.append('local report package SHA mismatch')
        ref=subprocess.run(['git','-C',str(ROOT/'source_git'),'ls-remote','origin','refs/heads/'+git['branch']],capture_output=True,text=True,timeout=90)
        if ref.returncode or not ref.stdout.split() or ref.stdout.split()[0]!=git.get('commit'):errors.append('final remote Git ref differs')
        if verify_assets:
            for item in inv['items']:
                p=(ROOT/item['relative']).resolve()
                try:p.relative_to(ROOT.resolve())
                except ValueError:errors.append('asset outside task root');continue
                if not p.is_file() or p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:errors.append('restore asset differs '+item['relative'])
    script=Path('/usr/bin/shutdown')
    if not script.is_file() or sha(script)!=policy.get('official_script_sha256'):errors.append('official AutoDL shutdown script changed')
    audit.update(policy_sha256=sha(ROOT/'queue/power_policy.json'),authorization_id=policy.get('authorization_id'),errors=errors,ready=not errors)
    write(ROOT/'power/latest_audit.json',audit);return audit

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--intent-sha');a=p.parse_args();assert a.prepare != a.execute
    audit=inspect(verify_assets=a.prepare)
    if not audit['ready']:print(json.dumps(dict(status='WAITING_FOR_DEPENDENCIES',errors=audit['errors'])),flush=True);return
    intent_path=ROOT/'power/shutdown_intent.json'
    if a.prepare:
        intent=dict(schema='autodl.verified_delivery_shutdown.v1',command=['bash','/usr/bin/shutdown'],created_unix=time.time(),audit_sha256=sha(ROOT/'power/latest_audit.json'),**{k:audit[k] for k in ['boot_id','hostname','gpu','policy_sha256','authorization_id','local_delivery_ack_sha256','restore_inventory_sha256','git_commit']})
        write(intent_path,intent);print(json.dumps(dict(status='INTENT_READY',sha256=sha(intent_path),intent=intent)),flush=True);return
    assert a.intent_sha and sha(intent_path)==a.intent_sha
    intent=read(intent_path);ack=read(ROOT/'power/local_shutdown_intent_ack.json')
    assert ack['intent_sha256']==a.intent_sha and ack['boot_id']==audit['boot_id'] and ack['authorization_id']==audit['authorization_id']
    for k in ['boot_id','hostname','gpu','policy_sha256','authorization_id','local_delivery_ack_sha256','restore_inventory_sha256','git_commit']:assert intent[k]==audit[k],k
    result=dict(state='EXECUTING_OFFICIAL_AUTODL_SHUTDOWN',intent_sha256=a.intent_sha,started_unix=time.time(),command=intent['command'],boot_id=audit['boot_id'])
    write(ROOT/'power/shutdown_execution.json',result);print(json.dumps(result),flush=True)
    done=subprocess.run(intent['command'],text=True,capture_output=True,timeout=60);result.update(state='OFFICIAL_COMMAND_RETURNED',returncode=done.returncode,stdout=done.stdout,stderr=done.stderr,returned_unix=time.time());write(ROOT/'power/shutdown_execution.json',result);print(json.dumps(result),flush=True)
    if done.returncode:raise SystemExit(done.returncode)

if __name__=='__main__':main()
