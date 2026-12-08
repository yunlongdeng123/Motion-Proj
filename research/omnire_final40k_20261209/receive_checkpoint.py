"""Retrieve lossless gzip bytes and restore exact canonical checkpoint bytes."""
from pathlib import Path
import argparse,gzip,hashlib,json,shlex,subprocess
from types import SimpleNamespace
from chunk_download import main as download
def main(a):
    p=Path(a.output);gz=p.with_name(p.name+'.gz')
    download(SimpleNamespace(remote=a.remote,output=str(gz),workers=a.workers,chunk_mb=8,prefix=None))
    metadata=json.loads(subprocess.check_output(['ssh','-T','wm-vgpu-1011','cat '+shlex.quote(a.remote+'.json')]))
    temporary=p.with_name(p.name+'.decoded');h=hashlib.sha256()
    with gzip.open(gz,'rb') as f,temporary.open('wb') as out:
        for b in iter(lambda:f.read(8*1048576),b''):h.update(b);out.write(b)
    assert h.hexdigest()==metadata['original_sha256'];assert temporary.stat().st_size==metadata['original_bytes'];temporary.replace(p)
    receipt=dict(bytes=metadata['original_bytes'],sha256=h.hexdigest(),transport='lossless gzip; canonical bytes restored',compressed_receipt=str(gz.with_name(gz.name+'.receipt.json')),remote_metadata=metadata)
    p.with_name(p.name+'.receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(dict(output=str(p),**receipt)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--remote',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=6);main(p.parse_args())
