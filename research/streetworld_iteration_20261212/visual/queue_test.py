"""Probe responsiveness to moving traffic under the visual queue guard. No future labels."""
from range_replay import *
from release import Release
mod={'hold':QueueDriver,'open':Driver,'adapt':Release}
def scenarios(t,x,m,kind):
    # Pulse the two stopped cars in front. 24 leads 10, hence it starts earlier.
    # Both use the same trapezoidal longitudinal profile. Every other NPC uses Adaptive.
    y=m.advance(x,t)
    if kind=='still':return y
    accel=1.5 if kind=='go' else .9
    for key,begin in [(24,30),(10,36)]:
        j=int(np.flatnonzero(m.ids==key)[0])
        u=x[0,j];v=u[4];h=u[3]
        a=accel if begin<=t<begin+16 else -accel if 62<=t<78 else 0.
        after=max(0,v+.1*a)
        delta=.05*(after+v)
        y[0,j]=u.copy()
        y[0,j,:2]+=delta*np.array([np.cos(h),np.sin(h)])
        y[0,j,4:]=[after,(after-v)*10,0,u[7]+delta]
    return y
def overlap(s,m):
    # Segment check all subjects with linear interpolation at 10 ms.
    A,B=np.triu_indices(len(m.ids),k=1)
    def sat(x):
        a,b=x[...,A,:],x[...,B,:]
        da,db=m.dims[A],m.dims[B]
        d=a-b
        c,s=abs(np.cos(d[...,3])),abs(np.sin(d[...,3]))
        axes=[]
        for p,r,t in ((a,da,db),(b,db,da)):
            ca,sa=np.cos(p[...,3]),np.sin(p[...,3])
            axes.extend([.5*(r[:,0]+c*t[:,0]+s*t[:,1])-abs(ca*d[...,0]+sa*d[...,1]),
                         .5*(r[:,1]+c*t[:,1]+s*t[:,0])-abs(-sa*d[...,0]+ca*d[...,1])])
        return (np.minimum.reduce(axes)>0)&(abs(d[...,2])<.5*(da[:,2]+db[:,2]))
    q=s[1:]-s[:-1];q[:,:,3]=np.arctan2(np.sin(q[:,:,3]),np.cos(q[:,:,3]))
    z=s[:-1,None]+q[:,None]*np.arange(1,11)[None,:,None,None]/10
    contact=sat(z).reshape(-1,len(A))
    base=sat(s[0])
    def details(mask):return [[int(m.ids[A[i]]),int(m.ids[B[i]])] for i in np.flatnonzero(mask)]
    return dict(initial=details(base),new=details(contact.any(0)&~base),ego=bool(contact[:,A==0].any()))
def test(cam,seed,kind,control,dst):
    inp=WOS/'inputs/local065.json';m=Adaptive(read(inp),seed,int(sha(inp)[:8],16))
    cam.reset_scene(m);tr=Bridge();d=mod[control]()
    x=m.init();initial=x[0,0,0];series=[];states=[x[0,:,:4].copy()]
    start=time.time();folder=dst/f'{seed}_{kind}_{control}';folder.mkdir(parents=True,exist_ok=True)
    for t in range(80):
        im,_=cam.shoot(x[0],'rgb')
        imgs=np.hsplit(im,3)
        dets=tr.update(imgs,predictions(cam.net,imgs))
        act=d.act(x[0,0,4],x[0,0,3],dets)
        row=dict(image=rgbsha(im),x=x[0,0,0]-initial,metres=gap(x[0],m),v=x[0,0,4],a=act['a'],estimate=act['estimated_m'],
                 raw=act.get('visual_estimate',act['estimated_m']),mode=act['reason'])
        series.append(row)
        if seed==113 and kind=='go':assert cv2.imwrite(str(folder/f'{t:02}.png'),im)
        y=scenarios(t,x,m,kind)
        y[0,0]=visual_step(x[0,0],act)
        x=y;states.append(x[0,:,:4].copy())
        assert np.isfinite(x).all()
    traj=np.stack(states)
    np.save(folder/'trajectory.npy',traj)
    metrics=dict(seed=seed,scene=kind,policy=control,contacts=overlap(traj,m),gap_min_m=min(r['metres'] for r in series),
        gap_end_m=gap(x[0],m),speed_end=x[0,0,4],ego_progress_m=x[0,0,0]-initial,after_lead_moves_m=x[0,0,0]-initial-series[36]['x'],
        lead_progress_m=traj[-1,cam.slot[10],0]-traj[0,cam.slot[10],0],release_s=next((i*.1 for i,e in enumerate(series) if e['mode']=='release'),None),
        seconds=time.time()-start,source=digest(traj),files={n:sha(ROOT/n) for n in ['release.py','queue_test.py','driver.py','guardian.py']})
    print('finished',metrics,time.ctime(),flush=True)
    write(folder/'out.json',dict(metrics=metrics,series=series))
def main():
    dst=ROOT/'queue_test';sensor=Sensor()
    for f in sensor.rig:f.threads=int(os.getenv('TEST_THREADS','2'))
    for item in sys.argv[1:]:
        seed,kind,policy=item.split('_')
        assert kind in ['still','go','slow'] and policy in mod
        assert not (dst/item/'out.json').exists()
        print(item,time.ctime(),flush=True)
        test(sensor,int(seed),kind,policy,dst)
if __name__=='__main__':main()
