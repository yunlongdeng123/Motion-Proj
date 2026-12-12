"""Which RGB triplets have simultaneous measured support? Do not retime a displaced real camera."""
from audit import *
from world import World
import math
def measure(w,conf):
    manifest=read(R/'recam/prepared/keep/manifest.json')
    sources={(r['raw'],r['camera']):r['source'] for r in manifest['rows']}
    actual={}
    for j in range(70,151):
        imgs=[]
        for camera in CAMS:
            row=sources[j,camera];assert sha(row['path'])==row['sha256']
            img=cv2.imread(row['path'])
            assert img.shape==(480,832,3)
            imgs.append(cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA))
        actual[j]=np.hstack(imgs)
    results={}
    for run in conf:
        base=HERE/run if run=='r2' else ROOT/run
        for path in sorted((base/'cases').glob('*.json')):
            states=read(path)['states']
            if run=='r2' and path.stem!='recam':continue
            rows=[]
            for s in states:
                j=s['raw']
                if s['vision'].get('healthy')==False:continue
                c,yaw=valid_pose(s)
                drift=[];ang=[]
                for o in s['agents']:
                    ref=w.log[j][o['id']]
                    drift.append(float(np.linalg.norm([o[k]-ref[k] for k in ['x','y','z']])))
                    ang.append(abs(math.remainder(o['yaw']-ref['yaw'],2*math.pi))*180/math.pi)
                a=max(drift);b=max(ang)
                exact=max(c,yaw,a,b)<1.e-7
                nearcam=c<=.10 and yaw<=.1
                near=nearcam and a<=.2 and b<=2
                # Restrict dynamic support to the two front tracks, since the rear car is outside the field of view.
                ids=[i for i,o in enumerate(s['agents']) if o['id'] in ('A3','A9')]
                front=nearcam and all(drift[i]<=.2 and ang[i]<=2 for i in ids)
                errs=None
                if nearcam:
                    img=cv2.imread(str(base/f'frames/{path.stem}/raw{j:03}.png'))
                    assert rgbsha(img)==s['rgb_sha']
                    errs=[float(cv2.PSNR(u,v)) for u,v in zip(np.hsplit(img,3),np.hsplit(actual[j],3))]
                rows.append(dict(raw=j,cam=c,yaw=yaw,actor=a,heading=b,exact=exact,near_camera=nearcam,near_all=near,near_front=front,psnr=errs))
            counts={k:[r['raw'] for r in rows if r[k]] for k in ('exact','near_camera','near_all','near_front')}
            stats={k:float(np.mean([r['psnr'] for r in rows if r[k]])) if counts[k] else None for k in counts}
            results[run+'/'+path.stem]=dict(n=len(rows),counts={k:len(v) for k,v in counts.items()},raw=counts,mean_view_dB=stats,peak_pose_m=max(r['cam'] for r in rows))
            print(run,path.stem,results[run+'/'+path.stem]['counts'],flush=True)
    return dict(sources_verified=243,camera_m=.10,camera_deg=.1,actor_m=.20,actor_deg=2,exact_tolerance=1.e-7,results=results,code=sha(__file__))
if __name__=='__main__':write(ROOT/f'support_{sys.argv[1]}.json',measure(World(),sys.argv[1:]))
