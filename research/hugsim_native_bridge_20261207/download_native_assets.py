from pathlib import Path
import urllib.request,json,hashlib,time
r=Path(__file__).resolve().parent
proxy=json.loads(Path('/root/autodl-tmp/_wsjob/driving_bev_pre_gpu_20261206/network.json').read_text())['proxy']
opener=urllib.request.build_opener(urllib.request.ProxyHandler({'https':proxy,'http':proxy}))
ids=['2024_07_05_15_57_10','2024_07_05_10_58_02','2024_07_05_16_10_02','2024_07_02_14_20_29','2024_07_05_11_02_48']
records=[]
for vehicle in ids:
 url='https://huggingface.co/api/datasets/XDimLab/HUGSIM/tree/main/3DRealCar/'+vehicle
 with opener.open(url,timeout=90) as f:listing=json.load(f)
 print('VEHICLE',vehicle,[(x['path'],x.get('size')) for x in listing],flush=True)
 for item in listing:
  if Path(item['path']).name not in ['gs.pth','wlh.json']:continue
  p=r/'assets'/item['path'];p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists() or p.stat().st_size!=item['size']:
   with opener.open('https://huggingface.co/datasets/XDimLab/HUGSIM/resolve/main/'+item['path'],timeout=180) as f:data=f.read()
   assert len(data)==item['size'];temp=p.with_suffix(p.suffix+'.tmp');temp.write_bytes(data);temp.replace(p)
  digest=hashlib.sha256(p.read_bytes()).hexdigest();expected=item.get('lfs',{}).get('oid')
  if expected:assert expected==digest,(str(p),expected,digest)
  records.append(dict(path=str(p.relative_to(r)),bytes=p.stat().st_size,sha256=digest,source='https://huggingface.co/datasets/XDimLab/HUGSIM/resolve/main/'+item['path']))
  (r/'assets/download_receipt.json').write_text(json.dumps(records,indent=2)+'\n')
print('COMPLETE',len(records),flush=True)
