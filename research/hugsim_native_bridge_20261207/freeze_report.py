"""Mirror the final local workbench by reusing verified remote evidence files."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[1]
OUT=WORKSPACE/'deliverables/research/hugsim_native_bridge_20261207'
REMOTE='/root/autodl-tmp/_wsjob/hugsim_native_bridge_20261207';PY=REMOTE+'/env/bin/python'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def remote(code):
    p=subprocess.run(['ssh','-o','ConnectTimeout=15','wm-vgpu-1011',PY,'-'],input=code,capture_output=True,text=True,timeout=180)
    assert p.returncode==0,p.stderr[-3000:]
    return json.loads(p.stdout)


def main():
    assert json.loads((ROOT/'local_acceptance.json').read_text(encoding='utf-8'))['status']=='PASSED'
    (ROOT/'status.json').write_text(json.dumps(dict(status='LOCAL_VERIFIED',phase='DELIVERED',public_native_episodes=4,scene065_native_rule_episodes=4,control_diagnostic_episodes=5),indent=2)+'\n',encoding='utf-8')
    from build_workbench import main as build
    build()
    source=OUT/'source';source.mkdir(exist_ok=True)
    for p in list(ROOT.glob('*.py'))+[ROOT/'README.md']:
        shutil.copy2(p,source/p.name)
    receipt=json.loads((ROOT/'remote_archive_receipt.json').read_text());raw=ROOT/'extracted'/receipt['sha256'][:16]
    for directory in ['vendor/HUGSIM','official_client','control']:
        shutil.copytree(raw/directory,source/directory,dirs_exist_ok=True)
    shutil.copy2(raw/'official_source_manifest.json',source/'official_source_manifest.json')
    shutil.copy2(raw/'environment_freeze.txt',source/'environment_freeze.txt')
    with zipfile.ZipFile(OUT/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(source.rglob('*')):
            if p.is_file():z.write(p,'source/'+p.relative_to(source).as_posix())
    excluded={'file_manifest.json','publication.json','remote_publication_receipt.json'}
    manifest={p.relative_to(OUT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in excluded}
    encoded=json.dumps(manifest,indent=2)+'\n';manifest_sha=hashlib.sha256(encoded.encode()).hexdigest()
    (OUT/'file_manifest.json').write_text(encoded,encoding='utf-8')
    header="import hashlib,json,shutil,zipfile\nfrom pathlib import Path\nROOT=Path(%r)\nmanifest=json.loads(%r)\nkey=%r\nout=ROOT/'report_snapshots'/key\nout.mkdir(parents=True,exist_ok=True)\n"%(REMOTE,json.dumps(manifest),manifest_sha[:16])
    prepare=header+"""missing=[]
for name,entry in manifest.items():
 target=(out/name).resolve();assert target.is_relative_to(out.resolve())
 candidates=[ROOT/'viewer_data'/name,ROOT/name]
 if name.startswith('source/'):candidates.append(ROOT/name[len('source/'):])
 source=next((p for p in candidates if p.is_file() and p.resolve().is_relative_to(ROOT) and p.stat().st_size==entry['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']),None)
 if source:
  target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
 else:missing.append(name)
print(json.dumps(dict(missing=missing,path=str(out))))
"""
    plan=remote(prepare);archive=ROOT/'report_delta.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in plan['missing']:z.write(OUT/name,name)
    p=subprocess.run(['scp',str(archive),'wm-vgpu-1011:'+REMOTE+'/report_delta.zip'],capture_output=True,text=True,timeout=180);assert p.returncode==0,p.stderr[-1000:]
    verify=header+"""with zipfile.ZipFile(ROOT/'report_delta.zip') as z:
 for item in z.infolist():
  assert item.filename in manifest
  target=(out/item.filename).resolve();assert target.is_relative_to(out.resolve())
  target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(item))
for name,entry in manifest.items():
 p=out/name
 assert p.is_file() and p.stat().st_size==entry['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256'],name
(out/'file_manifest.json').write_text(json.dumps(manifest,indent=2)+'\\n')
result=dict(status='VERIFIED',files=len(manifest),path=str(out),manifest_sha256=hashlib.sha256((out/'file_manifest.json').read_bytes()).hexdigest())
(ROOT/'publication/report_receipt.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
"""
    result=remote(verify);assert result['manifest_sha256']==manifest_sha
    publication=dict(status='LOCAL_AND_REMOTE_VERIFIED',manifest_sha256=manifest_sha,files=len(manifest),remote=result,raw_archive=receipt,
        transferred_delta_bytes=archive.stat().st_size,reused_remote_files=len(manifest)-len(plan['missing']),git=json.loads((ROOT/'git_receipt.json').read_text()))
    (ROOT/'report_publication.json').write_text(json.dumps(publication,indent=2)+'\n',encoding='utf-8')
    (OUT/'publication.json').write_text(json.dumps(publication,indent=2)+'\n',encoding='utf-8')
    (OUT/'remote_publication_receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=publication['status'],files=len(manifest),manifest_sha256=manifest_sha,delta_bytes=archive.stat().st_size)),flush=True)


if __name__=='__main__':main()
