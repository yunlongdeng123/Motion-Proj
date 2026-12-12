"""Attribute all-neighbor radial TTC and image changes to specific scene channels."""
from prepare import *
from collections import Counter
import sys
sys.path.insert(0,str(HERE.parent/'official'))
from score_cases import velocity,vec
def analyse(path):
    states=read(path)['states']
    prev_ego=None; prev={};leaders=[];ttc=[];match=Counter();mae=[];render=[]
    for s in states:
        e=s['ego'];v=velocity(e,prev_ego,.1,1.458)
        match.update(s['vision']['matches'].keys())
        if prev_ego is not None:
            candidates=[]
            for o in s['agents']:
                k=o['id'];r=.27*o['length'] if k in s['controlled'] else 0.
                u=velocity(o,prev.get(k),.1,r)
                dr=(vec(o)-vec(e))[:2]; rate=float(dr@(v-u)[:2])
                if rate>.001*np.linalg.norm(dr):candidates.append((float(dr@dr/rate),k))
            z,k=min(candidates) if candidates else (float('inf'),'none')
            leaders.append(k);ttc.append(z)
        prev={o['id']:o for o in s['agents']};prev_ego=e
        if path.stem=='recam':
            rgb=cv2.imread(str(path.parents[1]/f"frames/recam/raw{s['raw']:03d}.png"))
            if render:
                mae.append([float(cv2.absdiff(u,w).mean()) for u,w in zip(np.hsplit(rgb,3),np.hsplit(render[-1],3))])
            render=[rgb]
    r=path.parents[1].name
    metrics=read(HERE.parent/'official'/f'loop_metrics_{r}.json')['cases'][path.stem]
    assert abs(metrics['metrics']['TTC']-np.mean(np.array(ttc)>=5))<1e-7
    out=dict(frames=len(states),decision_steps=len(ttc),min_radial_by_actor=dict(Counter(leaders)),min_s=min(ttc),best_s=max(ttc),matches=dict(match))
    if mae:out['frame_delta_mae_bgr']=np.mean(mae,axis=0)
    return out
if __name__=='__main__':
    for r in ['r2','r3']:
        result={p.stem:analyse(p) for p in sorted(Path(r+'/cases').glob('*.json'))}
        write(r+'/attribution.json',result)
        print(r,result['recam'])
