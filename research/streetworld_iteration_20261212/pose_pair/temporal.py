"""Use upstream WorldLens temporal-consistency functions. Only feature I/O is replaced."""
from images import *
import sys,torch,ast
from torch.nn import functional as F
E=B/'eval';sys.path[:0]=[str(E/'wl_deps'),str(E/'third_party/WorldLens'),str(W.parent/'worldlens/deps')]
assert not torch.cuda.is_available()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
from worldbench.videogen.generation.temporal_consistency.temporal_consistency import TEMPORAL_CONSISTENCY,clip_transform
class Temporal(TEMPORAL_CONSISTENCY):
    def get_video_image_feature(self,video_path,image_transform):return self.embeddings[video_path]
# Reuse the metric adapter without running its independent environment settings.
src=E/'worldlens.py'
for fn in ast.parse(src.read_text()).body:
    if isinstance(fn,ast.FunctionDef) and fn.name in ['require','paired_report']:
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'))
CAMERAS=CAMS
@torch.inference_mode()
def run():
    for f in read(E/'official_sources.json')['worldbench/WorldLens']['files']:
        assert sha(E/'third_party/WorldLens'/f['path'])==f['sha256']
    model=E/'assets/ViT-B-32.pt'
    assert sha(model)=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    scorer=Temporal('candidate',local_save_path=str(model))
    transform=clip_transform(224);result={}
    features={c:{} for c in CAMS}
    t=time.monotonic()
    for m in ['actual']+sys.argv[2:]:
        cache=W/'tmp'/('feature_'+m+'.npy')
        if not cache.exists():
            out=[]
            for j in range(0,len(Q),4):
                batch=np.stack([images(i,m) for i in Q[j:j+4]])
                x=torch.Tensor(batch.reshape(-1,240,416,3)[:,:,:,::-1].copy()).permute(0,3,1,2)
                out.append(F.normalize(scorer.clip_model.encode_image(transform(x)),p=2,dim=-1))
            data=torch.cat(out).reshape(81,3,-1)
            assert torch.isfinite(data).all()
            np.save(cache,data.numpy())
        else:data=torch.from_numpy(np.load(cache))
        assert data.shape==(81,3,512)
        for k,c in enumerate(CAMS):features[c]['source' if m=='actual' else m]=data[:,k]
        if m!='actual':
            result[m]=paired_report(scorer,features,m)
            result[m]['nonanchor']=paired_report(scorer,{c:{n:v[1:] for n,v in p.items()} for c,p in features.items()},m)
            write(W/(sys.argv[1]+'.json'),dict(results=result,adapter_sha=sha(src),source_sha=sha(E/'official_sources.json'),model_sha=sha(model)))
        print(m,'seconds',time.monotonic()-t,'TS',result.get(m,{}).get('native_ts'),flush=True)
    assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
