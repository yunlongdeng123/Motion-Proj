"""Replay summary reductions in FP32 and FP64, leaving inference and original summary untouched."""
from inputs import *
import crosscheck
def main():
    src=W/'match1';base=read(src/'matched_summary.json')
    report=dict(base)
    audit={'original_summary_sha':sha(src/'matched_summary.json'),'fp32_equal':True,'fp64_vs_fp32_max':{},'plans':{k:sha(src/(k+'.json')) for k in ('native','recam','blank')}}
    for m1,m2,k in [('native','recam',''),('native','blank','native_vs_blank'),('recam','blank','recam_vs_blank')]:
        dest=base[k] if k else base
        key1='one_s_m' if k else 'mean_pair_L2_1s_m';key3='three_s_m' if k else 'mean_pair_L2_3s_m'
        result={}
        for dt in (np.float32,np.float64):
            P=lambda s:np.array([x['plan'] for x in read(src/(s+'.json'))],dtype=dt)
            e=np.linalg.norm(P(m1)-P(m2),axis=2)
            result[dt]={key1:e[:,:2].mean(),key3:e.mean(),'by_horizon_m':e.mean(0),'first_second_each':e[:,:2].mean(1)}
        for name,val in result[np.float32].items():
            assert np.array_equal(val,dest[name]), (k,name)
        delta={name:np.max(np.abs(val-np.asarray(dest[name]))) for name,val in result[np.float64].items()}
        audit['fp64_vs_fp32_max'][k or 'native_vs_recam']=delta
        if k: report[k]=result[np.float64]
        else: report.update(result[np.float64])
    report['reduction']='fp64_from_saved_plans'
    write(W/'precision_audit.json',audit)
    write(W/'matched_summary.json',report)
    print(audit)
    # Inject only the double-precision summary into the unchanged scalar cross-check.
    old=crosscheck.load
    crosscheck.load=lambda p:old(W/'matched_summary.json' if Path(p)==Path('match1/matched_summary.json') else p)
    crosscheck.plancheck('match1',['native','recam'],70,81)
if __name__=='__main__':main()
