"""Check both photometric fidelity and upstream WorldLens temporal consistency on held-out variants."""
from inputs import *
import sys,time
B=J/'streetworld_recam_20261212/eval'
sys.path[:0]=[str(B),str(B/'wl_deps'),str(B/'third_party/WorldLens')]
import worldlens as wl
os.environ.update(MPLCONFIGDIR=str(W/'.mpl'),OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
import torch
from torch.nn import functional as F
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_available()
from worldbench.videogen.generation.temporal_consistency.temporal_consistency import TEMPORAL_CONSISTENCY,clip_transform
class Temporal(TEMPORAL_CONSISTENCY):
    def get_video_image_feature(self,video_path,image_transform):
        return self.embeddings[video_path]
@torch.inference_mode()
def main():
    for f in read(B/'official_sources.json')['worldbench/WorldLens']['files']:
        assert sha(B/'third_party/WorldLens'/f['path'])==f['sha256']
    model=B/'assets/ViT-B-32.pt';assert sha(model)==wl.MODEL_SHA
    scorer=Temporal('candidate',local_save_path=str(model))
    transform=clip_transform(224)
    ds=Dataset();features={c:{} for c in wl.CAMERAS};t=time.monotonic()
    output={}
    for method in ['actual','recam','s1','guard','mix']:
        psnr=[];mae=[]
        for c in wl.CAMERAS:
            chunks=[]
            for j in range(0,199,16):
                batch=[]
                for i in range(j,min(j+16,199)):
                    im=ds.image(i,c,method)
                    if method!='actual':
                        a=ds.image(i,c,'actual')
                        psnr.append(cv2.PSNR(im,a))
                        mae.append(cv2.absdiff(im,a).mean())
                    batch.append(im[:,:,::-1])
                x=torch.Tensor(np.stack(batch)).permute(0,3,1,2)
                chunks.append(F.normalize(scorer.clip_model.encode_image(transform(x)),p=2,dim=-1))
            features[c]['source' if method=='actual' else method]=torch.cat(chunks)
            print(method,c,round(time.monotonic()-t,1),flush=True)
        if method!='actual':
            metrics=wl.paired_report(scorer,features,method)
            metrics.update(psnr_db=float(np.mean(psnr)),mae=float(np.mean(mae)),views=597)
            output[method]=metrics
            write(W/'appearance.json',output)
            print(method,metrics['native_ts'],metrics['psnr_db'],flush=True)
if __name__=='__main__':main()
