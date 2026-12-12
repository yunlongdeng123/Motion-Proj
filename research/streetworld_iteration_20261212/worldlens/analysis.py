"""WorldLens Eq.15 and separate logged trajectory deviation."""
from inputs import *
import sys
def series(v):
    return dict(mean=float(np.mean(v)),median=float(np.median(v)),p90=float(np.percentile(v,90)),maximum=float(np.max(v)))
def standard(delta):
    mag=np.linalg.norm(delta,axis=-1);one=mag[:,:2].mean(1)
    return dict(de1_m=series(one),de3_m=series(mag.mean(1)),by_horizon_m=mag.mean(0),phase_means_m=[one[i::5].mean() for i in range(5)],first_99=one[:99].mean(),last_100=one[99:].mean(),per_frame_1s=one)
def main():
    ds=Dataset();out=W/sys.argv[1];pred={}
    log=[]
    for i in range(169):
        pose=ds.T[i]@L2E
        log.append([(np.linalg.inv(pose)@ds.T[i+j]@L2E)[:2,3] for j in range(5,31,5)])
    log=np.array(log)
    for name in sys.argv[2:]:
        rows=read(out/(name+'.json'))
        assert [r['raw'] for r in rows]==list(range(199))
        assert [r['phase'] for r in rows]==[i%5 for i in range(199)]
        pred[name]=np.array([r['plan'] for r in rows])
        assert pred[name].shape==(199,6,2) and np.isfinite(pred[name]).all()
    metric={}
    for name,p in pred.items():
        metric[name]=dict(paired=standard(p-pred['actual']),log_deviation=standard(p[:169]-log))
        q=metric[name]['paired']
        print(name,'DE',q['de1_m']['mean'],'holdout',q['last_100'],'vs driven',metric[name]['log_deviation']['de1_m']['mean'])
    if 'recam' in pred:
        for name in pred:
            pair=metric[name]['paired'];delta=pair['per_frame_1s']-metric['recam']['paired']['per_frame_1s']
            pair['relative_to_recam']=dict(win_frames=(delta<-1e-6).sum(),tie_frames=(np.abs(delta)<=1e-6).sum(),loss_frames=(delta>1e-6).sum(),delta_m=delta.mean(),block_means_20frames_m=[delta[j:j+20].mean() for j in range(0,199,20)])
    write(out/'evaluation.json',dict(results=metric,horizons_s=[.5,1.,1.5,2.,2.5,3.],n=199,logged_horizon_complete_n=169,protocol='WorldLens Eq.15 one-second metric applied to five interleaved 2Hz histories; 3s secondary. Same camera poses, BGR, 3 black rear cameras, straight command. Not nuScenes leaderboard.'))
if __name__=='__main__':main()
