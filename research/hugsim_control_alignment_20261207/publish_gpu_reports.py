"""SHA-publish both local reports, reusing existing remote images and case bytes."""
import hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[1]
REMOTE='/root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207'
NAMES=['hugsim_control_alignment_20261207','hugsim_control_alignment_gpu_20261207']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def remote(code):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','wm-vgpu-1011','/root/miniconda3/bin/python','-'],input=code,capture_output=True,text=True,encoding='utf-8',timeout=240)
    assert p.returncode==0,p.stderr[-1500:]
    return json.loads(p.stdout)


def main():
    publication=ROOT/'gpu_publication';publication.mkdir(exist_ok=True);manifest={};sources={}
    gpu=WORKSPACE/'deliverables/research'/NAMES[1];shutil.copy2(ROOT/'git_receipt.json',gpu/'git_receipt.json')
    excluded={'file_manifest.json','delivery_complete.json','gpu_delivery_complete.json','remote_publication_receipt.json'}
    for name in NAMES:
        out=WORKSPACE/'deliverables/research'/name
        for path in sorted(out.rglob('*')):
            if not path.is_file() or path.name in excluded:continue
            key=name+'/'+path.relative_to(out).as_posix();manifest[key]=dict(bytes=path.stat().st_size,sha256=sha(path));sources[key]=path
    encoded=(json.dumps(manifest,indent=2)+'\n').encode('utf-8');digest=hashlib.sha256(encoded).hexdigest();(publication/'manifest.json').write_bytes(encoded)
    header="from pathlib import Path\nimport hashlib,json,shutil,zipfile\nr=Path("+repr(REMOTE)+")\nm=json.loads("+repr(json.dumps(manifest))+ ")\nkey="+repr(digest[:16])+"\nout=r/'report_snapshots'/key\nout.mkdir(parents=True,exist_ok=True)\n"
    plan=remote(header+"""missing=[]
for name,e in m.items():
 target=(out/name).resolve();assert target.is_relative_to(out.resolve())
 if target.exists() and target.stat().st_size==e['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==e['sha256']:continue
 relative=name.split('/',1)[1];candidates=[r/'gpu_job/viewer_data'/relative,r/relative]
 source=next((p for p in candidates if p.is_file() and p.stat().st_size==e['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256']),None)
 if source:target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
 else:missing.append(name)
print(json.dumps(dict(missing=missing,path=str(out))))
""")
    archive=publication/'report_delta.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in plan['missing']:z.write(sources[name],name)
    subprocess.run(['scp','-q','-o','BatchMode=yes',str(archive),'wm-vgpu-1011:'+REMOTE+'/report_delta.zip'],check=True,timeout=240)
    receipt=remote(header+"""with zipfile.ZipFile(r/'report_delta.zip') as z:
 for item in z.infolist():
  assert item.filename in m
  target=(out/item.filename).resolve();assert target.is_relative_to(out.resolve())
  target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(item))
for name,e in m.items():
 p=out/name;assert p.is_file() and p.stat().st_size==e['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256'],name
encoded=(json.dumps(m,indent=2)+'\\n').encode('utf-8');(out/'manifest.json').write_bytes(encoded)
receipt=dict(status='BOTH_REPORTS_SHA_VERIFIED',files=len(m),manifest_sha256=hashlib.sha256(encoded).hexdigest(),remote_path=str(out),delta_bytes=(r/'report_delta.zip').stat().st_size)
(r/'report_publication_receipt.json').write_bytes((json.dumps(receipt,indent=2)+'\\n').encode('utf-8'))
print(json.dumps(receipt))
""")
    assert receipt['manifest_sha256']==digest
    for key,value in manifest.items():assert sha(sources[key])==value['sha256'],key
    for name in NAMES:
        out=WORKSPACE/'deliverables/research'/name
        local={k.split('/',1)[1]:v for k,v in manifest.items() if k.startswith(name+'/')}
        (out/'file_manifest.json').write_bytes((json.dumps(local,indent=2)+'\n').encode('utf-8'))
        (out/'remote_publication_receipt.json').write_bytes((json.dumps(receipt,indent=2)+'\n').encode('utf-8'))
    (publication/'receipt.json').write_bytes((json.dumps(receipt,indent=2)+'\n').encode('utf-8'));print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
