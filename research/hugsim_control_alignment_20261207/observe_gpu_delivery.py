"""Observe the running experiment and fetch its complete archive, with SHA verification."""
import hashlib,json,subprocess,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REMOTE='/root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207'


def ssh(code):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','wm-vgpu-1011','/root/miniconda3/bin/python','-'],input=code,capture_output=True,text=True,encoding='utf-8',timeout=40)
    if p.returncode:raise RuntimeError(p.stderr[-1200:])
    return json.loads(p.stdout)


def main():
    previous=None;start=time.monotonic()
    while True:
        record=ssh("from pathlib import Path\nimport json\nr=Path("+repr(REMOTE)+")\ns=json.loads((r/'queue/state.json').read_text())\np=r/'queue/formal_summary.json'\nf=json.loads(p.read_text()) if p.exists() else {'episodes':[]}\na=r/'publication/receipt.json'\nc=r/'collector_complete.json'\nprint(json.dumps(dict(state=s,formal_count=len(f['episodes']),archive=json.loads(a.read_text()) if a.exists() and c.exists() else None,collector_log=(r/'collector.log').read_text()[-1800:])))\n")
        key=(record['state']['status'],record['formal_count'],bool(record['archive']))
        if key!=previous:print(json.dumps(record,ensure_ascii=False),flush=True);previous=key
        (ROOT/'gpu_live_status.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        assert not record['state']['status'].startswith('ENGINEERING_FAILED'),record
        if record['archive']:break
        assert time.monotonic()-start<7200,'Observer time limit; experiment state preserved'
        time.sleep(20)
    receipt=record['archive'];folder=ROOT/'gpu_transfer';folder.mkdir(exist_ok=True);target=folder/'gpu_results.tar.gz'
    subprocess.run(['scp','-q','-o','BatchMode=yes','wm-vgpu-1011:'+receipt['archive'],str(target)],check=True,timeout=1800)
    assert target.stat().st_size==receipt['bytes']
    digest=hashlib.sha256()
    with target.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):digest.update(block)
    assert digest.hexdigest()==receipt['sha256']
    out=ROOT/'gpu_extracted';out.mkdir(exist_ok=True);observed={};manifest=None
    with tarfile.open(target,'r:gz') as archive:
        for member in archive:
            assert member.isfile(),member.name
            dest=(out/member.name).resolve();assert dest.is_relative_to(out.resolve())
            dest.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();n=0
            with archive.extractfile(member) as src,dest.open('wb') as output:
                for block in iter(lambda:src.read(8<<20),b''):output.write(block);h.update(block);n+=len(block)
            observed[member.name]=dict(bytes=n,sha256=h.hexdigest())
            if member.name=='manifest.json':manifest=json.loads(dest.read_text(encoding='utf-8'))
    assert manifest and len(manifest)==receipt['files']
    for name,value in manifest.items():assert observed[name]==value,name
    result=dict(status='DOWNLOADED_EXTRACTED_ALL_SHA_VERIFIED',archive=receipt,local=str(target),files_verified=len(manifest),formal_count=record['formal_count'])
    (ROOT/'gpu_archive_acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
