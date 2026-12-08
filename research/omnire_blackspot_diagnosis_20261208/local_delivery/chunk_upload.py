"""Upload one owned archive over parallel SSH streams with per-part checks."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,shlex,subprocess,time

def remote(code,data=None):
    r=subprocess.run(['ssh','-T','-o','ConnectTimeout=20','wm-vgpu-1011','python3 -c '+shlex.quote(code)],input=data,capture_output=True,check=True)
    return r.stdout.decode()

def main(a):
    source=Path(a.source);assert a.remote.startswith('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/archives/')
    count=(source.stat().st_size+8388607)//8388608
    partdir=a.remote+'.parts';remote('from pathlib import Path;p=Path('+repr(partdir)+');p.mkdir(parents=True,exist_ok=True)')
    start=time.monotonic()
    def upload(i):
        with source.open('rb') as f:f.seek(i*8388608);data=f.read(8388608)
        sha=hashlib.sha256(data).hexdigest();target=partdir+'/'+f'{i:05}.bin'
        code='from pathlib import Path;import hashlib,sys;p=Path('+repr(target)+');b=sys.stdin.buffer.read();assert hashlib.sha256(b).hexdigest()=='+repr(sha)+';p.write_bytes(b);print(hashlib.sha256(p.read_bytes()).hexdigest())'
        for attempt in range(3):
            try:assert remote(code,data).strip()==sha;return dict(part=i,sha256=sha,bytes=len(data))
            except Exception:
                if attempt==2:raise
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(upload,range(count)):
            rows.append(row);print(json.dumps(dict(complete=len(rows),total=count,seconds=round(time.monotonic()-start,1))),flush=True)
    expected=hashlib.sha256(source.read_bytes()).hexdigest()
    code='''from pathlib import Path
import hashlib,json
p=Path(REMOTE);root=Path(PARTDIR);h=hashlib.sha256()
with p.open('xb') as out:
 for row in ROWS:
  b=(root/(str(row['part']).zfill(5)+'.bin')).read_bytes();assert hashlib.sha256(b).hexdigest()==row['sha256'];h.update(b);out.write(b)
assert h.hexdigest()==EXPECTED
print(json.dumps(dict(bytes=p.stat().st_size,sha256=h.hexdigest())))
'''.replace('REMOTE',repr(a.remote)).replace('PARTDIR',repr(partdir)).replace('ROWS',repr(rows)).replace('EXPECTED',repr(expected))
    record=json.loads(remote(code));assert record['bytes']==source.stat().st_size and record['sha256']==expected
    source.with_suffix(source.suffix+'.upload.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--remote',required=True);p.add_argument('--workers',type=int,default=6);main(p.parse_args())
