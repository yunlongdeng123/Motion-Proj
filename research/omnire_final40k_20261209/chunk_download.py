"""SSH binary chunk retrieval, immutable SHA-verified inputs, resumable on D:."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,subprocess,time

def main(a):
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    assert a.remote.startswith('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/')
    chunk=a.chunk_mb*1048576
    code="import pathlib,hashlib,json;p=pathlib.Path("+repr(a.remote)+");n="+str(chunk)+";f=p.open('rb');hs=[];whole=hashlib.sha256()\nwhile True:\n b=f.read(n)\n if not b:break\n whole.update(b);hs.append(hashlib.sha256(b).hexdigest())\nprint(json.dumps(dict(bytes=p.stat().st_size,sha256=whole.hexdigest(),chunks=hs)))"
    import shlex
    result=subprocess.run(['ssh','-T','wm-vgpu-1011','python3 -c '+shlex.quote(code)],capture_output=True,check=True)
    meta=json.loads(result.stdout);meta.update(remote=a.remote,chunk_bytes=chunk)
    parts=target.with_name(target.name+'.parts');parts.mkdir(exist_ok=True)
    (parts/'manifest.json').write_text(json.dumps(meta,indent=2))
    if a.prefix:
        prefix=Path(a.prefix)
        if prefix.exists():
            with prefix.open('rb') as f:
                for i,h in enumerate(meta['chunks']):
                    b=f.read(chunk)
                    if hashlib.sha256(b).hexdigest()!=h:break
                    p=parts/f'{i:05}.bin'
                    if not p.exists():p.write_bytes(b)
    started=time.monotonic()
    def get(i):
        p=parts/f'{i:05}.bin';expected=meta['chunks'][i]
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==expected:return i,'cached'
        temp=parts/f'{i:05}.partial'
        for attempt in range(4):
            with temp.open('wb') as f:
                proc=subprocess.run(['ssh','-T','-o','ConnectTimeout=20','wm-vgpu-1011',
                    'dd',f'if={a.remote}','bs=1048576',f'skip={i*a.chunk_mb}',f'count={a.chunk_mb}','status=none'],stdout=f,stderr=subprocess.PIPE)
            if proc.returncode==0 and hashlib.sha256(temp.read_bytes()).hexdigest()==expected:
                temp.replace(p);return i,'verified'
        raise RuntimeError((i,proc.returncode,proc.stderr.decode(errors='replace')))
    done=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,state in pool.map(get,range(len(meta['chunks']))):
            done+=1;print(json.dumps(dict(part=i,state=state,complete=done,total=len(meta['chunks']),seconds=round(time.monotonic()-started,1))),flush=True)
    temporary=target.with_name(target.name+'.verified_build');whole=hashlib.sha256()
    with temporary.open('wb') as out:
        for i,h in enumerate(meta['chunks']):
            b=(parts/f'{i:05}.bin').read_bytes();assert hashlib.sha256(b).hexdigest()==h
            whole.update(b);out.write(b)
    assert temporary.stat().st_size==meta['bytes'];assert whole.hexdigest()==meta['sha256'];temporary.replace(target)
    meta['sha256']=whole.hexdigest();meta['transfer_seconds']=time.monotonic()-started
    target.with_name(target.name+'.receipt.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(dict(output=str(target),bytes=meta['bytes'],sha256=whole.hexdigest(),seconds=meta['transfer_seconds'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--remote',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--chunk-mb',type=int,default=8);p.add_argument('--prefix');main(p.parse_args())
