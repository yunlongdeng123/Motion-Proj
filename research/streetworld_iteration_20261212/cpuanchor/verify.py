"""CPU validation and motion test. Exports JSON only, all dense arrays stay on host."""
from extract import *
import shadows,payload
from scipy.spatial.transform import Rotation
from PIL import Image
def compare(x,y):
    a=np.abs(x-y)
    return dict(mae=float(a.mean()),p99=float(np.quantile(a,.99)),max=float(a.max()))
def motion(k,world,deg,delta):
    R=Rotation.from_euler('z',deg,degrees=True).as_matrix()
    M=np.eye(4);M[:3,:3]=R
    M[:3,3]=world+delta-R@world
    return M
@torch.inference_mode()
def audit(k,obj):
    d=payload.load(k);aux=payload.load_aux(k)
    for key,a in d.items():
        assert a.flags.c_contiguous and np.isfinite(a).all()
        assert a.dtype==(np.int32 if key=='tag' else np.float32)
    auxx=aux['local_xyz']
    assert len(auxx)==len(d['tag']) and len(auxx)==2735729
    bank=Bank(obj);p,q,av=bank.pose(aux['model_time'])
    poses=Rotation.from_quat(q.numpy()[:,[1,2,3,0]]).as_matrix()
    receiver=aux['receiver']
    shadow=ReceiverShadow(obj['shadow']['plane'],scale,A)
    shadow.load_state_dict(obj['shadow'])
    cam=aux['local_T'].astype(float)
    subset=np.arange(0,len(d['tag']),17)
    rays=auxx[subset].astype(float)-cam[:3,3]
    rays=rays/np.linalg.norm(rays,axis=1,keepdims=True)
    direction=np.einsum('bij,bj->bi',d['direction'][d['tag'][subset]],rays@O)
    raw_color=(eval_sh(3,d['sh'][subset].transpose(0,2,1),direction)+.5).clip(0)
    after=raw_color*d['shadow'][subset,None]
    color=compare(after,d['color'][subset])
    assert color['max']<1.e-4,color
    # Independent reconstruction of every retained position from original tracking fields.
    n=aux['static_count']
    keep=np.isin(obj['owner'].numpy(),np.array(A)[av.numpy()])
    assert np.array_equal(obj['owner'].numpy()[keep],d['tag'][n:])
    assert d['tag'][:n].max()==0
    lookup=np.zeros(256,int);lookup[A]=np.arange(len(A));j=lookup[d['tag'][n:]]
    expected=np.einsum('bij,bj->bi',poses[j],obj['dynamic'][1].numpy()[keep])+p.numpy()[j]
    xyz=compare(expected*U,auxx[n:]);assert xyz['max']<1e-4,xyz
    # Check covariance as independent ellipsoid construction, Euler-free quaternion normalization.
    idx=np.arange(0,len(j),97)
    ref=obj['dynamic']
    local_R=Rotation.from_quat(ref[5].numpy()[keep][idx][:,[1,2,3,0]]).as_matrix()
    axes=O.T@poses[j[idx]]@local_R
    radii=np.exp(ref[4].numpy()[keep][idx].astype(float))*U
    cov=(axes*radii[:,None,:]**2)@axes.transpose(0,2,1)
    gt=cov[:,[0,0,0,1,1,2],[0,1,2,1,2,2]]
    covariance=compare(gt,d['cov'][n:][idx]);assert covariance['max']<2e-5,covariance
    with np.load(W.parents[1]/'streetworld_recam_20261212/loop/cache/070.npz') as z:
        cm=z['T'+str(k)]
        assert np.max(abs(cm[:3,3]-d['T'][:3,3]))<.0002
        assert np.max(abs(cm[:3,:3]-d['T'][:3,:3]))<1e-6
    # Compare fresh per-actor transforms against the model's original ReceiverShadow.factor.
    tests={}
    changes={
        10:motion(k,aux['centers'][A.index(10)]@O+origin,17.,np.array([2.3,-1.,.05])),
        4:motion(k,aux['centers'][A.index(4)]@O+origin,-12.,np.array([1.,.5,0.])),
        2:motion(k,aux['centers'][A.index(2)]@O+origin,-30.,np.array([-.5,.6,.2]))}
    for name,moves,allowed in [('native',{},set(A)),('rotate_translate',changes,set(A)),('delete',{},set(A)-{2,4,10}),('clear',{},set())]:
        active=av.clone();P=p.clone();Q=q.clone()
        D=np.eye(4);D[:3,3]=offset
        for i,tag in enumerate(A):
            if tag not in allowed:active[i]=False;continue
            if tag not in moves:continue
            m=norm@np.linalg.inv(D)@moves[tag]@D@np.linalg.inv(norm)
            P[i]=p.new_tensor(m[:3,:3])@p[i]+p.new_tensor(m[:3,3])
            dq=q.new_tensor(Rotation.from_matrix(m[:3,:3]).as_quat()[[3,0,1,2]])
            Q[i]=qmul(dq[None],q[i:i+1])[0]
        target=shadow.factor(obj['static'][1][receiver],P,Q,bank.half_dims,active).numpy()
        if name=='native':assert np.array_equal(target,d['shadow'][receiver])
        I,trial=shadows.factors(k,moves,allowed)
        assert np.array_equal(I,receiver)
        err=compare(trial,target)
        assert err['max']<.0005 and err['mae']<1e-6
        if name=='clear':assert np.min(trial)==1
        err['change_from_native']=float(np.max(abs(trial-d['shadow'][I])))
        tests[name]=err
    start=time.perf_counter()
    for i in range(64):shadows.factors(k,changes,set(A))
    ms=(time.perf_counter()-start)*1000/64
    summary=dict(camera=cams[k],time=float(aux['model_time']),points=len(auxx),active_tags=np.unique(d['tag']).tolist(),receivers=len(receiver),
        dynamic_positions_m=xyz,sh_color=color,covariance_m2=covariance,shadows=tests,shadow_ms=ms)
    print(summary,flush=True)
    return summary
if __name__=='__main__':
    obj=torch.load(str(W/'inference.pt'),weights_only=False,map_location='cpu',mmap=True)
    result={k:audit(k,obj) for k in (0,1,2)}
    assert not torch.cuda.is_initialized()
    (W/'audit.json').write_text(json.dumps(dict(cameras=result,current_cpu_affinity=sorted(os.sched_getaffinity(0)),cuda=False,
        origin='S1 35000 raw070 camera-time payload',files={p.name:digest(p) for p in sorted(W.glob('*070_*.npz'))}),indent=2)+'\n')
