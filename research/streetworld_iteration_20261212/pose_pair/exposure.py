"""Second offline query with measured exposure interpolation for actor rigid transforms."""
from render import *
from collections import Counter
def transforms(geo):
    frames=json.loads(gzip.open(A/'physics/map_tracks.json.gz').read())['frames']
    counts=Counter()
    changes=[]
    G={};starts={}
    def at(i,j,lag):
        entry=geo[i]['actors'][j]
        counts['actor_views']+=1
        # Last frame or track exit: use a one-step backward velocity, never read labels beyond raw150.
        t=i+1 if i<150 and j in geo[i+1]['actors'] else i-1
        if t not in geo or j not in geo[t]['actors']:
            counts['held']+=1;return m4(entry)
        counts['interpolated' if t>i else 'extrapolated']+=1
        dest=geo[t]['actors'][j]
        alpha=lag/((frames[t]['timestamp_us']-frames[i]['timestamp_us'])*1e-6)
        assert .3<abs(alpha)<.7
        du=np.array(frames[t]['map_offset'])-frames[i]['map_offset']
        obj={name:entry[name]+alpha*(dest[name]-entry[name]-du[idx]) for idx,name in enumerate(['x','y','z'])}
        obj['yaw']=entry['yaw']+alpha*math.remainder(dest['yaw']-entry['yaw'],2*math.pi)
        return m4(obj)
    for i in Q:
        G[i]=[]
        for k,cam in enumerate(geo[i]['cams']):
            moves={}
            for tag,t in live.TAGS.items():
                if t-1 not in geo[i]['actors']:continue
                now=at(i,t-1,cam['lag'])
                if i==70:
                    starts[tag,k]=now;continue
                m=now@np.linalg.inv(starts[tag,k]);moves[tag]=m
                p0=m4(geo[70]['actors'][t-1])[:,3]
                changes.append(float(np.linalg.norm((m-geo[i]['motions'][tag])@p0)))
            assert set(moves)==set(geo[i]['motions'])
            G[i].append(moves)
    return G,dict(counts=counts,mean_shift_m=np.mean(changes),max_shift_m=max(changes),p90_shift_m=np.percentile(changes,90))
def main():
    geo,_=setup();motions,summary=transforms(geo)
    def protect(event,args):
        if event!='open' or isinstance(args[0],int):return
        p=Path(args[0]).resolve()
        if 'recam/prepared' in str(p) or 'recam/merged' in str(p):raise PermissionError(p)
        if p.parent==L/'cache' and p.name not in ['070.npz','index.json']:raise PermissionError(p)
        if p.suffix in ('.jpg','.png','.jpeg','.webp') and p.name!='raw070.png':raise PermissionError(p)
    sys.addaudithook(protect)
    s=Sensor()
    dest=W/'exposure_frames';dest.mkdir(exist_ok=True)
    log=W/'exposure_render.json';stats=read(log) if log.exists() else {'geometry':summary,'rows':{},'sha':sha(W/'exposure.py')}
    assert stats['sha']==sha(W/'exposure.py')
    for i in Q:
        f=dest/f'{i:03d}.npz'
        if str(i) in stats['rows']:
            assert stats['rows'][str(i)]==sha(f);continue
        ims=[]
        for k,(frame,src) in enumerate(zip(s.rig,s.source)):
            D=geo[i]['cams'][k]['D'];move=motions[i][k]
            image,z,owner=s.draw(frame,D,move,geo[i]['remove'])
            ims.append(merge(frame,s,src,D,move,image,z,owner))
        r={name:np.stack([u[name] for u in ims]) for name in ims[0]}
        if i==70:
            with np.load(W/'frames/070.npz') as p:
                assert all(np.array_equal(r[key],p[key]) for key in r)
        np.savez(W/'tmp/exposure.npz',**r)
        (W/'tmp/exposure.npz').replace(f)
        stats['rows'][str(i)]=sha(f);write(log,stats)
        if i%10==0:print('exposure',i,time.ctime(),flush=True)
    print('DONE',stats['geometry'])
if __name__=='__main__':main()
