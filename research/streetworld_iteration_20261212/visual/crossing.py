"""Diagnostic starts for two initially parked queue vehicles, with causal yielding.
Map ids are used only for initial intervention membership, never to select a pedestrian.
"""
from joint import *
def start_queue(t,x,m,kind,yielding=True):
    y=m.advance(x,t)
    if kind=='still':return y
    accel=1.50 if kind=='go' else .90
    for key,begin in ((24,30),(10,36)):
        j=int(np.flatnonzero(m.ids==key)[0])
        car=x[:,j]
        h=car[:,3];speed=car[:,4]
        u=np.stack((np.cos(h),np.sin(h)),-1)
        nominal=accel if begin<=t<begin+16 else -accel if 62<=t<78 else 0.
        a=np.full(len(x),nominal)
        if yielding:
            D=x[:,:,:2]-car[:,None,:2]
            ahead=(D*u[:,None]).sum(-1)
            side=D[:,:,1]*u[:,None,0]-D[:,:,0]*u[:,None,1]
            c=abs(np.cos(x[:,:,3]-h[:,None]));s=abs(np.sin(x[:,:,3]-h[:,None]))
            width=.5*(m.dims[j,1]+c*m.dims[:,1]+s*m.dims[:,0])
            length=.5*(m.dims[j,0]+c*m.dims[:,0]+s*m.dims[:,1])
            level=abs(x[:,:,2]-car[:,None,2])<2.5
            follow=m.car&level&(ahead>0)&(abs(side)<width+.15)
            lead_speed=np.maximum(0,x[:,:,4]*np.cos(x[:,:,3]-h[:,None]))
            cap=lead_speed+.84*(ahead-length-2.7-.55*speed[:,None])
            a=np.minimum(a,1.95*(np.where(follow,cap,100).min(1)-speed))
            # Predict pedestrians only from their current motion. Stop before their crossing corridor.
            idx=m.ped
            phi=x[:,idx,3]+m.slip[idx]-h[:,None]
            tau=np.arange(0.,3.01,.2)
            travel=x[:,idx,4,None]*tau
            px=ahead[:,idx,None]+np.cos(phi)[:,:,None]*travel
            py=side[:,idx,None]+np.sin(phi)[:,:,None]*travel
            inside=level[:,idx,None]&(px>0)&(np.abs(py)<width[:,idx,None]+.55)
            gap=np.where(inside,px-length[:,idx,None],100.).min((1,2),initial=100.)
            v_safe=np.sqrt(2*1.75*np.maximum(0,gap-1.65-.25*speed))
            a=np.minimum(a,2.7*(v_safe-speed))
            a=np.clip(a,-3.8,2.)
        nxt=np.maximum(0.,speed+.1*a)
        delta=.05*(nxt+speed)
        y[:,j]=car.copy()
        y[:,j,:2]+=delta[:,None]*u
        y[:,j,4:]=np.stack((nxt,(nxt-speed)*10,np.zeros_like(nxt),car[:,7]+delta),-1)
    return y
def diagnostics():
    from queue_test import overlap
    import time
    inp=WOS/'inputs/local065.json'
    out={}
    for seed in (113,17):
        m=Adaptive(read(inp),seed,int(sha(inp)[:8],16))
        for mode in ('go','slow'):
            for adapt in (False,True):
                x=m.init();seq=[x.copy()]
                for t in range(80):
                    x=start_queue(t,x,m,mode,adapt);seq.append(x.copy())
                seq=np.stack(seq,axis=1)
                new=[overlap(st[:,:,:4],m)['new'] for st in seq]
                j,k=[int(np.flatnonzero(m.ids==v)[0]) for v in [24,10]]
                record=dict(new_pairs=new,with_new_contact=sum(bool(p) for p in new),all_moving=int(np.sum(seq[:,-1,j,7]>0.)),
                    front_median_m=np.median(seq[:,-1,j,7]),lead_median_m=np.median(seq[:,-1,k,7]),min_brake_m_s2=seq[:,:,[j,k],5].min(),
                    history=sha(inp),traffic=digest(seq),count=len(seq))
                key=f'{seed}_{mode}_{adapt}';out[key]=record
                print(key,{p:record[p] for p in ('with_new_contact','all_moving','front_median_m','lead_median_m','min_brake_m_s2')},time.ctime(),flush=True)
    write(ROOT/'yield_check.json',dict(results=out,script=sha(__file__)))
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
if __name__=='__main__':diagnostics()
