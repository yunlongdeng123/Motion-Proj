"""Counterfactual perception replays. No future positions or projected identities enter the controller."""
from images import *
import cpu_live as live
import sys
def main():
    detector=live.Sensors();live.torch.set_num_threads(2)
    assert not live.torch.cuda.is_available()
    t=time.monotonic()
    for mode in sys.argv[1:]:
        wd=W/'observations';wd.mkdir(exist_ok=True)
        out=wd/(mode+'.json')
        assert not out.exists()
        track=live.Bridge();rows=[];old=0
        for i in Q:
            ims=images(i,mode)
            pool=live.predictions(detector.net,ims)
            dets=track.update(ims,pool)
            rows.append(dict(raw=i,sha=live.rgbsha(np.hstack(ims)),det=dets,proposals=len(pool)))
            if i%20==0:print(mode,i,len(dets),time.monotonic()-t,time.ctime(),flush=True)
        write(out,dict(model_sha=detector.model_hash,n=len(rows),data=rows,t=time.monotonic()-t))
        print('done',mode,flush=True)
    assert not live.torch.cuda.is_initialized()
if __name__=='__main__':main()
