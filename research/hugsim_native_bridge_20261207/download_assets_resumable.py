"""Resume official vehicle files and require the published LFS SHA256."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT=Path(__file__).resolve().parent
IDS=['2024_07_05_15_57_10','2024_07_05_10_58_02','2024_07_05_16_10_02','2024_07_02_14_20_29','2024_07_05_11_02_48']


def main():
    proxy=json.loads(Path('/root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206/network.json').read_text())['proxy']
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy,'http':proxy}))
    env=dict(os.environ,HTTP_PROXY=proxy,HTTPS_PROXY=proxy,ALL_PROXY=proxy)
    records=[]
    for vehicle in IDS:
        with opener.open('https://huggingface.co/api/datasets/XDimLab/HUGSIM/tree/main/3DRealCar/'+vehicle,timeout=90) as response:listing=json.load(response)
        for item in listing:
            if Path(item['path']).name not in ['gs.pth','wlh.json']:continue
            path=ROOT/'assets'/item['path'];path.parent.mkdir(parents=True,exist_ok=True)
            url='https://huggingface.co/datasets/XDimLab/HUGSIM/resolve/main/'+item['path']
            if not path.exists() or path.stat().st_size!=item['size']:
                part=path.with_suffix(path.suffix+'.part')
                for attempt in range(12):
                    command=['curl','--fail','--location','--retry','3','--retry-all-errors','--retry-delay','2',
                        '--connect-timeout','20','--max-time','600','--continue-at','-','--output',str(part),url]
                    result=subprocess.run(command,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
                    print(vehicle,path.name,'attempt',attempt,'bytes',part.stat().st_size if part.exists() else 0,'return',result.returncode,flush=True)
                    if result.returncode==0 and part.stat().st_size==item['size']:break
                    time.sleep(2)
                assert part.stat().st_size==item['size'],str(part)
                part.replace(path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest();expected=item.get('lfs',{}).get('oid')
            if expected:assert expected==digest,(path,expected,digest)
            records.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=digest,verified_lfs_sha256=bool(expected),source=url))
            (ROOT/'assets/download_receipt.json').write_text(json.dumps(records,indent=2)+'\n')
    print('ASSETS_COMPLETE',len(records),flush=True)


if __name__=='__main__':main()
