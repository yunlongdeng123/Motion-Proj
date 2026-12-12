"""Fixed-trajectory range test. Evaluation GT and log poses are confined to this scorer.
The same 80 input states drive alternative observers, no action is executed.
"""
from cpu_live import *
from media import export
def gap(x,m):
    # Along ego heading, front face of ego to nearest face of the aligned queue leader.
    j=int(np.nonzero(m.ids==10)[0][0])
    ego,lead=x[0],x[j]
    u=np.array([math.cos(ego[3]),math.sin(ego[3])])
    a=lead[3]-ego[3]
    assert abs(a)<.1 and abs(np.cross(u,lead[:2]-ego[:2]))<1.
    return (lead[:2]-ego[:2])@u-.5*(m.dims[0,0]+abs(math.cos(a))*m.dims[j,0]+abs(math.sin(a))*m.dims[j,1])
def replay():
    base=ROOT/'rgb_guard17'
    sample=read(base/'sample.json')
    assert sha(base/'events.json')==sample['events_sha']
    r=read(base/'events.json')[0]
    poses=np.load(base/'sample.npz')['states']
    assert digest(poses)==sample['trajectory_sha']
    inp=WOS/'inputs/local065.json'
    m=Adaptive(read(inp),17,int(sha(inp)[:8],16))
    poses=np.concatenate((m.start[None,:,:4],poses[0].transpose(1,0,2)))
    sensor=Sensor()
    for f in sensor.rig:f.threads=2
    sensor.reset_scene(m)
    legacy=Render(m,'rgb')
    exact=Render(m,'rgb')
    for i,(im,z,tag,K,C) in enumerate(exact.views):
        _,z,o=sensor.source[i];exact.views[i]=(im,z,o,K,C)
    label=['warp','warp_depth','native','online']
    flows={k:Bridge() for k in label}
    drivers={k:Driver() for k in label}
    rows=[];examples=[]
    for t,x in enumerate(poses[:-1]):
        v=m.start[0,4] if t==0 else r[t-1]['speed']
        s,views=sensor.shoot(x,'rgb')
        a,w=legacy.frame(x);b,q=exact.frame(x)
        assert rgbsha(np.hstack(a))==r[t]['rgb']
        native=[cv2.remap(f.rgb,sensor.xx,sensor.yy,cv2.INTER_LINEAR) for f in sensor.rig]
        assert all(digest(im)==view['native_rgb_sha'] for im,view in zip(native,views))
        obs={'native':native,'online':np.hsplit(s,3),'warp':a,'warp_depth':b}
        row=dict(t=t/10,true=gap(x,m),fill=w[1],fill_depth=q[1],native_fraction=views[1]['native_fraction'])
        for k in label:
            imgs=obs[k]
            ds=flows[k].update(imgs,predictions(sensor.net,imgs))
            act=drivers[k].act(v,x[0,3],ds)
            row[k]=act['estimated_m']
        rows.append(row)
        examples.append(np.hstack([obs[k][1] for k in ['warp','native','online']]))
        if t%10==0:print(t,row,time.ctime(),flush=True)
    table={}
    for key in label:
        a=np.array([(r[key]-r['true']) if r[key] is not None else np.nan for r in rows])
        ok=np.isfinite(a)
        table[key]=dict(valid=int(ok.sum()),mean_error_m=np.nanmean(a),mae_m=np.nanmean(abs(a)),p95_m=np.nanpercentile(abs(a),95),over_2m=int((a>2).sum()))
    print('summary',table,flush=True)
    folder=ROOT/'media_live01';video=export(ROOT,folder,'gap',examples)
    stats=dict(policy='fixed input, detector + 3 frame median, no odometry override',n=80,seed=17,index=0,anchor=70,poses='rgb_guard17',
        calibration=sensor.cal,trajectory=sample['trajectory_sha'],source=sha(base/'sample.json'),code=sha(__file__),
        version=identities(),table=table,rows=rows,video=video,detector_frames=320)
    write(ROOT/'gap.json',stats)
if __name__=='__main__':replay()
