"""Immutable data identities for detached queue jobs."""
import json
from align_common import ROOT,write,sha

def main():
    manifest={}
    for name in ['hugsim','physics','geometry','packets']:
        folder=ROOT/'data'/name
        manifest[name]={str(p.relative_to(folder)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(folder.rglob('*')) if p.is_file() and p.suffix in ['.json','.gz','.npz','.npy','.ply','.png','.jpg','.wkb'] and not p.name.startswith('attribution')}
    write(ROOT/'data/frozen_inputs.json',manifest);print('INPUT_FROZEN',sha(ROOT/'data/frozen_inputs.json'),flush=True)
if __name__=='__main__':main()
