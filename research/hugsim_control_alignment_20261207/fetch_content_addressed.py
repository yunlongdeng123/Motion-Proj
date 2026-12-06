"""Eight bounded SSH streams, chunk SHA, archive SHA and every reconstructed file SHA."""
import concurrent.futures,errno,hashlib,json,os,shlex,shutil,subprocess,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REMOTE='/root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207'
ARTIFACTS=Path('D:/worldsim_artifacts/hugsim_control_alignment_gpu_20261207')


def request(code):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','wm-vgpu-1011','/root/miniconda3/bin/python','-'],input=code,capture_output=True,text=True,encoding='utf-8',timeout=60)
    assert p.returncode==0,p.stderr[-1000:]
    return json.loads(p.stdout)


def main():
    started=time.monotonic()
    while True:
        data=request("from pathlib import Path\nimport json\np=Path("+repr(REMOTE+"/publication/cas_receipt.json")+")\nprint(p.read_text() if p.exists() else 'null')\n")
        if data:break
        assert time.monotonic()-started<900
        time.sleep(10)
    folder=ARTIFACTS/'cas_parts';folder.mkdir(parents=True,exist_ok=True)
    def fetch(part):
        target=folder/f"{part['index']:04}.bin"
        if target.exists() and target.stat().st_size==part['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==part['sha256']:return
        code="import sys;f=open("+repr(data['archive'])+",'rb');f.seek("+str(part['offset'])+");sys.stdout.buffer.write(f.read("+str(part['bytes'])+"))"
        command='/root/miniconda3/bin/python -c '+shlex.quote(code)
        for attempt in range(3):
            with target.open('wb') as output:
                p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','wm-vgpu-1011',command],stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.PIPE,timeout=240)
            if p.returncode==0 and target.stat().st_size==part['bytes'] and hashlib.sha256(target.read_bytes()).hexdigest()==part['sha256']:return
        raise RuntimeError('Chunk transfer failed: '+str(part['index']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for count,_ in enumerate(pool.map(fetch,data['chunks']),1):
            if count%8==0:print(json.dumps(dict(chunks_verified=count,total=len(data['chunks']),seconds=time.monotonic()-started)),flush=True)
    target=ARTIFACTS/'gpu_content_addressed.tar.gz';digest=hashlib.sha256()
    with target.open('wb') as output:
        for part in data['chunks']:
            block=(folder/f"{part['index']:04}.bin").read_bytes();output.write(block);digest.update(block)
    assert digest.hexdigest()==data['sha256'] and target.stat().st_size==data['bytes']
    blob_root=ARTIFACTS/'content';blob_root.mkdir(exist_ok=True);manifest=None;verified={}
    with tarfile.open(target,'r:gz') as archive:
        for item in archive:
            assert item.isfile(),item.name
            if item.name=='manifest.json':manifest=json.loads(archive.extractfile(item).read());continue
            assert item.name.startswith('blobs/') and len(item.name.split('/'))==2
            name=item.name.split('/')[1];dest=blob_root/name;h=hashlib.sha256();size=0
            with archive.extractfile(item) as src,dest.open('wb') as output:
                for block in iter(lambda:src.read(8<<20),b''):output.write(block);h.update(block);size+=len(block)
            assert h.hexdigest()==name;verified[name]=size
    assert len(verified)==data['unique_blobs'] and len(manifest)==data['files']
    out=(ARTIFACTS/'extracted').resolve();out.mkdir(exist_ok=True)
    for name,entry in manifest.items():
        assert verified[entry['sha256']]==entry['bytes']
        dest=(out/name).resolve()
        comparable=Path(str(dest).removeprefix(chr(92)*2+'?'+chr(92)))
        assert comparable.is_relative_to(out.resolve());dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==entry['sha256']
        else:
            try:os.link(blob_root/entry['sha256'],dest)
            except OSError as error:
                if getattr(error,'winerror',None)==1142 or error.errno==errno.EMLINK:shutil.copyfile(blob_root/entry['sha256'],dest)
                else:raise
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    result=dict(status='ALL_LOGICAL_FILES_LOSSLESS_SHA_VERIFIED',files_verified=len(manifest),unique_blobs_verified=len(verified),chunks_verified=len(data['chunks']),archive=data,local=str(target),extracted=str(out.resolve()),seconds=time.monotonic()-started)
    (ROOT/'gpu_archive_acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='archive'}),flush=True)


if __name__=='__main__':main()
