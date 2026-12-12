"""Separate queue following and crossing prediction. Only the two starter overrides
see the factor mask. General traffic and the pedestrian trajectories stay unchanged.
"""
from crossing import *
from queue_test import overlap
class Factor:
    def __init__(self,m,follow,cross):
        self.m=m
        self.car=m.car.copy() if follow else np.zeros_like(m.car)
        self.ped=m.ped.copy() if cross else np.zeros_like(m.ped)
    def __getattr__(self,k):return getattr(self.m,k)
def main():
    source=WOS/'inputs/local065.json'
    control=read(ROOT/'yield_check.json')['results']
    out={}
    for seed in [113,17]:
        m=Adaptive(read(source),seed,int(sha(source)[:8],16))
        j,k,p=[int(np.flatnonzero(m.ids==key)[0]) for key in [10,24,31]]
        for mode in ['go','slow']:
            ref=None
            for follow,cross in [(False,False),(True,False),(False,True),(True,True)]:
                f=Factor(m,follow,cross)
                x=m.init();s=[x]
                for t in range(80):x=start_queue(t,x,f,mode,True);s.append(x)
                z=np.stack(s,axis=1)
                if ref is None:ref=z[:,:,p]
                assert np.array_equal(z[:,:,p],ref)
                pairs=[overlap(row[:,:,:4],m)['new'] for row in z]
                if follow==cross:
                    baseline=control[f'{seed}_{mode}_{cross}']
                    assert pairs==baseline['new_pairs'] and digest(z)==baseline['traffic']
                count={}
                for row in pairs:
                    for a,b in row:count[f'{a}-{b}']=count.get(f'{a}-{b}',0)+1
                name=f'{seed}_{mode}_{int(follow)}{int(cross)}'
                out[name]=dict(seed=seed,mode=mode,following=follow,crossing=cross,affected=sum(bool(v) for v in pairs),
                              episodes=32,counts=count,sha=digest(z),ped_sha=digest(z[:,:,p]),
                              front_median_m=np.median(z[:,-1,k,7]),lead_median_m=np.median(z[:,-1,j,7]))
                print(name,out[name]['affected'],count,flush=True)
    write(ROOT/'cross_ablate.json',dict(results=out,source=sha(source),policy=sha(ROOT/'crossing.py'),script=sha(__file__)))
if __name__=='__main__':main()
