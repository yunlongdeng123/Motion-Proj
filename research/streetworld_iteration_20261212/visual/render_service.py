"""Use the pinned 35K renderer. Save target buffers on the server only."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'streetworld_recam_20261212/loop'))
import native_worker as native
from native_worker import *
class Capture(native.Renderer):
    def render(self,cam):
        img,z,o,full=super().render(cam)
        if self.allowed is not None:self.targets.append((img,o))
        return img,z,o,full
    def apply(self,req):
        out=Path(req['output']).resolve()
        assert ROOT in out.parents and out.suffix=='.npy'
        self.targets=[]
        # The original worker writes into the legacy directory only. Redirect this scratch file to a unique temporary directory.
        with tempfile.TemporaryDirectory(dir=HERE) as stage:
            p=Path(stage)/'img.npy'
            info=super().apply(dict(req,output=str(p)))
            img=np.load(p)
        assert len(self.targets)==3
        native_img=np.hstack([a for a,b in self.targets])
        owners=np.hstack([b for a,b in self.targets])
        np.save(out,img)
        np.save(out.with_name('native.npy'),native_img)
        np.save(out.with_name('owner.npy'),owners)
        return info
if __name__=='__main__':
    native.Renderer=Capture
    native.main()
