"""Read only original checkpoint and retain inference fields locally to accelerator host."""
import os,hashlib,json,gzip,time
from pathlib import Path
W=Path(__file__).resolve().parent;S=W.parents[1]/'S1_front3_vehicle_box_only_20261210'
CP=Path(json.loads((S/'extension40/selected.json').read_bytes())['checkpoint'])
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def run():
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    budget=int(Path('/sys/fs/cgroup/memory.max').read_text())
    mem=dict((a,int(b)) for a,b in (v.split() for v in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines()))
    assert budget-mem['anon']-mem['file_mapped']>8*2**30
    assert digest(CP)=='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
    print('START',time.ctime(),flush=True)
    with gzip.open(CP,'rb') as f:
        obj=torch.load(f,map_location='cpu',weights_only=False)
    assert obj['step']==35000 and obj['method']=='SH' and obj['handoff'] is None
    print(obj.keys(),time.ctime())
    out={k:obj[k] for k in ['bank','receiver_cache','shadow','shadow_contract','step','method']}
    for name in ['static','dynamic']:
        param=obj[name]
        print(name,[(x if isinstance(x,(int,float)) else list(x.shape) if torch.is_tensor(x) else type(x).__name__) for x in param])
        out[name]=[param[0]]+[x.detach() for x in param[1:7]]
    out['owner']=obj['dynamic'][18].detach()
    out['env']=obj['environment'][0].detach()
    print('env',out['env'].shape,'bank',list(out['bank']),'receiver',out['receiver_cache']['indices'].shape,'shadow',list(out['shadow']))
    assert not torch.cuda.is_initialized()
    for k in ['static','dynamic']: assert out[k][0]==3
    dest=W/'inference.pt'
    assert not dest.exists()
    torch.save(out,str(W/'tmp/source.pt'))
    (W/'tmp/source.pt').rename(dest)
    print('DONE',dest.stat().st_size,time.ctime())
if __name__=='__main__':run()
