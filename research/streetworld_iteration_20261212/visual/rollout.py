"""Camera-only ego feedback; StreetWorld NPCs and scene labels are outside its input boundary."""
from continuity import *
from world import *
from driver import Driver
from capture import guarded
import inspect

class Fast(Sensors):
    def observe(self,raw,ego,ref,controlled,log,kind='rgb'):
        # Native CPU warp with exactly the same control motion as R3. Return before detector/association.
        raise NotImplementedError
def bind_fast():
    import textwrap,sensors
    src=textwrap.dedent(inspect.getsource(Sensors.observe)).split('    tensors=')[0]
    ns=vars(sensors).copy()
    exec(compile(src+'    return np.hstack(imgs),dict(views=diag)\n','sensors.py:warp','exec'),ns)
    Fast.observe=ns['observe']
def view(w,cam,s,kind,gpu):
    raw=s['raw']
    if gpu:
        image,rec=cam.render(raw,pose(s['ego'])@np.linalg.inv(pose(s['ref_ego'])),w.ctrl,w.log[raw],kind)
        views=[dict(fill=v['native_fraction'],rgb_sha=rgbsha(i),**v) for v,i in zip(rec['views'],np.hsplit(image,3))]
    else:
        image,rec=cam.observe(raw,s['ego'],s['ref_ego'],w.ctrl,w.log[raw],kind)
        views=rec['views']
    return image,views

def loop(w,cam,dest,name,gpu):
    t=time.time();s=w.reset();hit=None
    kind='native' if name.startswith('native') else 'rgb'
    masked=name.endswith('_off') or name.endswith('_open')
    driver=Driver(not name.endswith('_open'));tracker=Track()
    record=dest/'frames'/name;record.mkdir(exist_ok=False,parents=True)
    for i in range(81):
        raw=s['raw']
        image,views=view(w,cam,s,kind,gpu)
        healthy=not (masked and raw>=85)
        if not healthy:
            image.fill(0)
            for v in views:v['rgb_sha']=rgbsha(image[:,:W])
        imgs=np.hsplit(image,3)
        pool=predictions(cam.net,imgs)
        ds=tracker.update(imgs,pool) if 'track' in name else [dict(d,via='detect',age=0) for d in pool if d['score']>=.30]
        # Freeze the ego output before joining any privileged evaluation labels.
        ego=s['ego']
        act=driver.act(ego['v'],ego['yaw'],ds,healthy)
        if 'brake' in name and 1.5<=s['t_s']<3.:
            act['a']=-3.;act['reason']='intervention';driver.a=-3.
        w.label(s,hit)
        assert cv2.imwrite(str(record/f'raw{raw:03}.png'),image,[cv2.IMWRITE_PNG_COMPRESSION,1])
        labeled=assess(ds,boxes_for(s['agents'],mats(s)))
        s['rgb_sha']=rgbsha(image)
        s['vision']=dict(views=views,detections=labeled,healthy=healthy,decision=act)
        if s['collision'] or i==80:break
        commands=w.decision(s,{},'recam')
        commands['ego']=act
        s['actions']=commands
        if i%20==0:print(name,raw,round(ego['v'],2),round(s['lead_gap_m'],2),act['reason'],round(act['a'],2),round(time.time()-t,2),flush=True)
        s,hit=w.step(s,commands)
    data=dict(case_id=name,dt_s=DT,route_xy=[xy(w.refs[i]).tolist() for i in range(70,151)],steering_route_xy=w.ego_route,states=w.history,
        source='scene-065 | raw070-150 | '+('35K' if gpu else 'warp'),rear_axle_to_center_m=1.458,wheelbase_m=2.8,elapsed_s=time.time()-t,
        reason='collision' if s['collision'] else 'horizon',model_sha=cam.model_hash,policy_sha=sha(ROOT/'driver.py'),
        cache_sha=sha('cache/index.json'),code={p.name:sha(p) for p in [HERE/'sensors.py',HERE/'world.py',HERE/'prepare.py',ROOT/'continuity.py',ROOT/'rollout.py',ROOT/'perception.py',ROOT/'driver.py']})
    write(dest/f'cases/{name}.json',data)
    info=summarize([q['vision']['detections'] for q in w.history])
    out=dict(info,reason=data['reason'],gap=s['lead_gap_m'],speed=s['ego']['v'],secs=data['elapsed_s'],side=sum(q['vision']['decision']['near_right'] for q in w.history))
    print('COMPLETE',name,out,time.ctime(),flush=True)
    return out
def main():
    mode,name,*cases=sys.argv[1:]
    if mode=='gpu':
        guarded(lambda w,cam:{c:loop(w,cam,cam.dest,c,True) for c in cases},name)
    else:
        assert mode=='cpu'
        bind_fast()
        w=World();cam=Fast()
        dest=ROOT/name;dest.mkdir(exist_ok=False)
        write(dest/'receipt.json',{c:loop(w,cam,dest,c,False) for c in cases})
if __name__=='__main__':main()
