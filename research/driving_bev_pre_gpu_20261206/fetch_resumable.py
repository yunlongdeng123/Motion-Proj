"""Range-based SSH retrieval with per-chunk hashes and preserved existing prefix."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

HOST='wm-vgpu-1011'
PY='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/env/bin/python'


def fetch(remote,destination,expected_sha,workers=6):
    destination=Path(destination);parts=destination.parent/(destination.name+'.ranges');parts.mkdir(exist_ok=True)
    size=16<<20
    code="import hashlib,json\np=%r\nf=open(p,'rb');out=[]\nwhile True:\n b=f.read(%d)\n if not b:break\n out.append(dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))\nprint(json.dumps(out))\n"%(remote,size)
    probe=subprocess.run(['ssh','-o','ConnectTimeout=15',HOST,PY,'-'],input=code,capture_output=True,text=True,timeout=120)
    assert probe.returncode==0,probe.stderr;manifest=json.loads(probe.stdout)
    seed=destination.with_suffix(destination.suffix+'.part')
    if seed.exists():
        with seed.open('rb') as f:
            for i,entry in enumerate(manifest):
                b=f.read(entry['bytes'])
                if len(b)!=entry['bytes']:break
                if hashlib.sha256(b).hexdigest()==entry['sha256']:
                    target=parts/f'{i:04}.part'
                    if not target.exists():target.write_bytes(b)
    def chunk(item):
        i,entry=item;target=parts/f'{i:04}.part'
        if target.exists() and target.stat().st_size==entry['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==entry['sha256']:return
        command="import sys\nf=open(%r,'rb');f.seek(%d);sys.stdout.buffer.write(f.read(%d))\n"%(remote,i*size,entry['bytes'])
        for attempt in range(5):
            temp=parts/f'{i:04}.pending'
            with temp.open('wb') as output:
                child=subprocess.Popen(['ssh','-o','ConnectTimeout=15',HOST,PY,'-'],stdin=subprocess.PIPE,stdout=output,stderr=subprocess.PIPE)
                _,error=child.communicate(command.encode(),timeout=300)
            if child.returncode==0 and temp.stat().st_size==entry['bytes'] and hashlib.sha256(temp.read_bytes()).hexdigest()==entry['sha256']:
                temp.replace(target);print('RANGE_VERIFIED',i,len(manifest),flush=True);return
            time.sleep(2)
        raise RuntimeError('Range retrieval failed: '+str(i))
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(chunk,enumerate(manifest)))
    assembled=destination.with_suffix(destination.suffix+'.assembled');digest=hashlib.sha256()
    with assembled.open('wb') as output:
        for i in range(len(manifest)):
            block=(parts/f'{i:04}.part').read_bytes();digest.update(block);output.write(block)
    assert digest.hexdigest()==expected_sha;assembled.replace(destination)
    (parts/'receipt.json').write_text(json.dumps(dict(sha256=expected_sha,chunks=manifest,workers=workers,status='VERIFIED'),indent=2)+'\n')
    return destination
