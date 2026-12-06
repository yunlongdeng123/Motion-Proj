"""保留已收前缀，以四路有界分段继续取回并逐文件核验。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import tarfile

WORK = Path(__file__).resolve().parents[4]
STAGE = WORK/'_remote/S1_geometry_components_20261207'
REMOTE = 'wm-vgpu-1011:/root/autodl-tmp/_wsjob/S1_geometry_components_20261207/'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    parts=STAGE/'chunks';parts.mkdir(exist_ok=True)
    subprocess.run(['scp',REMOTE+'chunks/receipt.json',str(parts/'receipt.json')],check=True)
    receipt=json.loads((parts/'receipt.json').read_text())
    prefix=STAGE/'evidence_downloaded_prefix.part'
    assert prefix.stat().st_size==receipt['prefix_bytes'] and sha(prefix)==receipt['prefix_sha256']
    def fetch(row):
        p=parts/row['name']
        if p.exists() and sha(p)==row['sha256']:return
        for attempt in range(3):
            r=subprocess.run(['scp','-o','BatchMode=yes','-o','ConnectTimeout=15',REMOTE+'chunks/'+row['name'],str(p)],capture_output=True)
            if r.returncode==0 and p.stat().st_size==row['bytes'] and sha(p)==row['sha256']:
                print('FETCHED',row['name'],flush=True);return
        raise RuntimeError(row['name'])
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,receipt['chunks']))
    dest=STAGE/'evidence.tar'
    with dest.open('wb') as f:
        for p in [prefix]+[parts/x['name'] for x in receipt['chunks']]:
            with p.open('rb') as s:
                for b in iter(lambda:s.read(8<<20),b''):f.write(b)
    expected=json.loads((STAGE/'evidence_receipt.json').read_text())
    assert dest.stat().st_size==expected['bytes'] and sha(dest)==expected['sha256']
    root=STAGE/'raw';root.mkdir(exist_ok=True)
    with tarfile.open(dest) as tar:
        for m in tar:
            target=(root/m.name).resolve()
            assert target.is_relative_to(root.resolve()) and m.isfile()
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(m) as s,target.open('wb') as f:
                for b in iter(lambda:s.read(8<<20),b''):f.write(b)
    rows=json.loads((root/'evidence_manifest.json').read_text())
    for row in rows:
        p=root/row['path'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],row['path']
    result=dict(status='VERIFIED',files=len(rows),archive_sha256=sha(dest),archive_bytes=dest.stat().st_size,
                retained_prefix_bytes=receipt['prefix_bytes'],workers=4)
    (STAGE/'local_verified.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':main()
