from prune import W,digest
import numpy as np
import json,torch,os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.set_num_threads(2)
src=W/'inference.pt';dest=W/'env.npy'
assert not dest.exists() and not (W/'env.json').exists()
env=torch.load(str(src),weights_only=False,map_location='cpu',mmap=True)['env'].detach().numpy()
assert env.shape==(6,1024,1024,3) and env.dtype==np.float32
assert np.isfinite(env).all() and not torch.cuda.is_initialized()
np.save(W/'tmp/env.npy',env,allow_pickle=False)
assert np.array_equal(env,np.load(W/'tmp/env.npy',mmap_mode='r'))
(W/'tmp/env.npy').rename(dest)
meta=dict(file=dest.name,sha256=digest(dest),bytes=dest.stat().st_size,shape=list(env.shape),dtype=str(env.dtype),
        channels='RGB',faces=['+X','-X','+Y','-Y','+Z','-Z'],ordering='face,v,u,channel',
        source='inference.pt',source_sha256=digest(src),key='env',verified_exact=True,
        projection='model-frame unit direction (x,y,z) -> (x,z,-y); nvdiffrast cube bilinear, minus 0.5 texel shift; no RGB clamp before transmittance blend')
(W/'tmp/env.json').write_text(json.dumps(meta,indent=2)+'\n')
(W/'tmp/env.json').rename(W/'env.json')
print(meta)
