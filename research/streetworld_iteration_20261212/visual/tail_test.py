"""Look four seconds beyond the original horizon. Preserve all state through t=8 and
extend driving noise via a separate seeded stream. Only image observations enter the policy.
"""
from fusion import *
from queue_test import overlap,gap,mod
from media import export
def evaluate(sensor,folder,ref,style,vis,method):
    mpath=WOS/'inputs/local065.json'
    seed=113;h=read(mpath)
    m=Adaptive(h,seed,int(sha(mpath)[:8],16))
    orig=read(ref/'out.json')
    traj=np.load(ref/'trajectory.npy')
    assert digest(traj)==orig['metrics']['source']
    sensor.reset_scene(m)
    rng=np.random.default_rng(np.random.SeedSequence([seed,991]))
    m.r=np.concatenate([m.r,rng.standard_normal((*m.r.shape[:-1],120))],axis=-1)
    track=Visibility() if vis else Bridge()
    driver=mod[method]()
    x=m.init();states=[x[0,:,:4].copy()];rows=[]
    for t in range(120):
        if t<80:
            bgr=cv2.imread(str(ref/f'{t:02}.png'))
            assert rgbsha(bgr)==orig['series'][t]['image']
        else:
            bgr,_=sensor.shoot(x[0],style)
        imgs=np.hsplit(bgr,3)
        det=track.update(imgs,predictions(sensor.net,imgs))
        act=driver.act(x[0,0,4],x[0,0,3],det)
        y=start_queue(t,x,m,'go',True)
        y[0,0]=visual_step(x[0,0],act)
        if t<80:
            assert act['a']==orig['series'][t]['a']
            assert np.array_equal(y[0,:,:4],traj[t+1])
        rows.append(dict(a=act['a'],speed=x[0,0,4],gap=gap(x[0],m),estimate=act['estimated_m'],mode=act['reason'],image=rgbsha(bgr)))
        if t>=80:assert cv2.imwrite(str(folder/f'{t:03}.png'),bgr)
        x=y;states.append(x[0,:,:4].copy())
    states=np.stack(states);np.save(folder/'trajectory.npy',states)
    record=dict(contacts=overlap(states,m),replay_steps=80,extra_steps=40,final_speed=x[0,0,4],final_gap_m=gap(x[0],m),
        gap_min_m=min([gap(x[0],m)]+[r['gap'] for r in rows]),progress_m=x[0,0,0]-states[0,0,0],
        response_m=x[0,0,0]-states[36,0,0],parent=sha(ref/'out.json'),state_sha=digest(states),script_sha=sha(__file__))
    write(folder/'result.json',dict(summary=record,rows=rows))
    print(folder.name,record,time.ctime(),flush=True)
def main():
    cam=SurfaceSensor()
    for f in cam.rig:f.threads=3
    dst=ROOT/'extension'
    refs={'hold':('queue_safe/113_go_hold','rgb',False,'hold'),'adapt':('queue_safe/113_go_adapt','rgb',False,'adapt'),
          'open':('queue_safe/113_go_open','rgb',False,'open'),'surface':('fusion/surface_visibility/113_go_adapt','surface',True,'adapt')}
    for name in ['hold','adapt','surface','open']:
        ref,*args=refs[name]
        folder=dst/name;folder.mkdir(exist_ok=True,parents=True)
        if (folder/'result.json').exists():continue
        evaluate(cam,folder,ROOT/ref,*args)
    def generate():
        for t in range(120):
            images=[]
            for name in ['hold','adapt','surface']:
                path=ROOT/refs[name][0]/f'{t:02}.png' if t<80 else dst/name/f'{t:03}.png'
                im=cv2.imread(str(path))
                assert rgbsha(im)==read(dst/name/'result.json')['rows'][t]['image']
                images.append(im[:,416:832])
            yield np.hstack(images)
    video=export(ROOT,ROOT/'media_live01','queue',generate())
    report=dict(video=video,summary={})
    for name in refs:
        data=read(dst/name/'result.json')
        report['summary'][name]=dict(**data['summary'],series=[[round(r['gap'],4),round(r['speed'],4)] for r in data['rows']])
    write(ROOT/'extended.json',report)
if __name__=='__main__':main()
