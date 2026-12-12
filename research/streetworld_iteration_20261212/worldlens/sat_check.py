"""Independent separating-axis check of open-loop contact frequencies and first-hit actor."""
from inputs import *
import gzip,collections
def sat(x,y,yaw,actors):
    cx,cy,L,B,phi,idx=actors.T
    dx,dy=cx-x,cy-y
    c=np.abs(np.cos(phi-yaw));s=np.abs(np.sin(phi-yaw))
    l,b=5.224/2,2.05/2
    def project(h):
        return np.abs(dx*np.cos(h)+dy*np.sin(h)),np.abs(dy*np.cos(h)-dx*np.sin(h))
    a1,a2=project(yaw);b1,b2=project(phi)
    ok=(a1<=l+L*c+B*s)&(a2<=b+L*s+B*c)&(b1<=L+l*c+b*s)&(b2<=B+l*s+b*c)
    return [int(v) for v in idx[ok]]
def main():
    meta=J/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'
    src=json.loads(gzip.open(meta).read())['frames']
    vehicles=[]
    linked={}
    arrivals=read('../visual/live01/cases/raw.json')['states'][0]['agents']
    for i,r in enumerate(src):
        actors=[]
        for q in r['boxes']:
            if q['type']!=1:continue
            pt=np.array(q['xyz'])+r['map_offset']
            L,B,_=q['dimensions']
            actors.append([pt[0],pt[1],L*.5,B*.5,q['yaw'],q['track_index']])
            if i==70:
                for obj in arrivals:
                    if np.linalg.norm(pt-[obj[k] for k in ['x','y','z']])<1e-6:
                        linked[q['track_index']]=obj['id']
        vehicles.append(np.asarray(actors))
    assert 'A9' in linked.values() and 'A3' in linked.values()
    runs={}
    for variant,expected in read('arena_run1.json')['runs'].items():
        records=read(W/'run1'/(variant+'.json'))
        first=collections.Counter();timeof=collections.Counter();contacts=0;multi=0
        for i,r in enumerate(records[:169]):
            T=np.array(src[i]['ego'])
            pos=T@np.array([1.458,0,.9,1]);pos[:3]+=src[i]['map_offset']
            yaw=math.atan2(T[1,0],T[0,0])
            xyh=[(pos[0],pos[1],yaw)]
            x0=y0=0.
            for right,forward in r['plan']:
                u,v=forward,-right
                h=yaw+math.atan2(v-y0,u-x0)
                px=pos[0]+math.cos(yaw)*u-math.sin(yaw)*v+1.458*(math.cos(h)-math.cos(yaw))
                py=pos[1]+math.sin(yaw)*u+math.cos(yaw)*v+1.458*(math.sin(h)-math.sin(yaw))
                xyh.append((px,py,h))
                x0,y0=u,v
            x,y,_=xyh[-1];static=math.hypot(x-pos[0],y-pos[1])<1
            for j,(x,y,h) in enumerate(xyh):
                hit=sat(x,y,yaw if static else h,vehicles[i+5*j])
                if hit:
                    contacts+=1;multi+=int(len(hit)>1)
                    first['+'.join(sorted(linked.get(k,'unmatched') for k in hit))]+=1
                    timeof[str(.5*j)]+=1
                    break
        nc=1-contacts/169
        assert abs(nc-expected['scores']['nc'])<1e-12
        out=dict(nc=nc,contact_segments=contacts,n=169,first_hit=dict(first),seconds=dict(timeof),simultaneous=multi)
        runs[variant]=out
        print(variant,out,flush=True)
    write(W/'sat_check.json',dict(runs=runs,source_sha=sha(meta),linked_by='xyz equality <1 micrometre at raw070 for log track indexing only'))
if __name__=='__main__':main()
