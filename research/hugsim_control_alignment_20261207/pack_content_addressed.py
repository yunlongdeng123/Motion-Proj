"""Losslessly deduplicate the already frozen archive by SHA, including every logical file."""
import hashlib,json,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def main():
    publication=ROOT/'publication';manifest=json.loads((publication/'manifest.json').read_text())
    payload=max(publication.glob('payload_*'),key=lambda p:p.stat().st_mtime);blobs={}
    for name,entry in manifest.items():blobs.setdefault(entry['sha256'],dict(path=name,bytes=entry['bytes']))
    target=publication/'gpu_content_addressed.tar.gz'
    with tarfile.open(target,'w:gz',compresslevel=3,dereference=True) as tar:
        for digest,entry in blobs.items():tar.add(payload/entry['path'],arcname='blobs/'+digest,recursive=False)
        tar.add(publication/'manifest.json',arcname='manifest.json',recursive=False)
    digest=hashlib.sha256();chunks=[];offset=0;size=8<<20
    with target.open('rb') as f:
        for index,block in enumerate(iter(lambda:f.read(size),b'')):
            digest.update(block);chunks.append(dict(index=index,offset=offset,bytes=len(block),sha256=hashlib.sha256(block).hexdigest()));offset+=len(block)
    receipt=dict(status='FROZEN_CONTENT_ADDRESSED',archive=str(target),bytes=target.stat().st_size,sha256=digest.hexdigest(),files=len(manifest),unique_blobs=len(blobs),logical_bytes=sum(v['bytes'] for v in manifest.values()),chunks=chunks)
    (publication/'cas_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='chunks'}),flush=True)


if __name__=='__main__':main()
