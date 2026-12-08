from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
WORK=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor');BASE=WORK/'deliverables/research/OmniRe_scene065_gpu_20261208'
def main():
    offsets=[-2,-1,-.5,-.25,-.1,0,.1,.25,.5,1,2]
    old=WORK/'_remote/S1_novel_view_diagnosis_20261207/raw'
    series=[]
    for model,label in [('s1','Original S1 10K'),('added5k','S1 front3 +5K')]:
        series.append((label,json.loads((old/model/'metrics.json').read_text())['rows']))
    for stage,label in [('5k','OmniRe 5K'),('25k','OmniRe 25K'),('40k','OmniRe 40K')]:
        p=WORK/f'_remote/OmniRe_scene065_gpu_20261208/sparse_depth_{stage}.json'
        if p.exists():series.append((label,json.loads(p.read_text())['rows']))
    plt.style.use('dark_background');fig,axs=plt.subplots(1,2,figsize=(12,4),dpi=160,layout='constrained');fig.patch.set_facecolor('#0b141e')
    values=[]
    for label,rows in series:
        for ax,key,title in zip(axs,['road_depth','static_depth'],['Road support','Static support']):
            y=[]
            for x in offsets:
                case=f'lat{x:+g}' if x else 'yaw+0'
                selected=[r for r in rows if r['raw'] in [119,194] and r['camera']=='CAM_FRONT' and r['case']==case]
                assert len(selected)==2
                n=[r[key]['n'] for r in selected];v=float(np.median([r[key]['p90_m'] for r in selected]));y.append(v)
                values.append(dict(model=label,metric=key,lateral_m=x,two_frame_median_p90_m=v,pixels=n))
            ax.plot(offsets,y,'-o',markersize=3,label=label);ax.set_title(title+' / raw119 + raw194');ax.set_facecolor('#0b141e');ax.grid(alpha=.15)
            ax.set_xlabel('Lateral displacement / m');ax.set_ylabel('Median of frame depth-error P90 / m');ax.legend(frameon=False,fontsize=8)
    fig.savefig(BASE/'sparse_depth_curve.png',facecolor=fig.get_facecolor());plt.close(fig)
    (BASE/'sparse_depth_curve.json').write_text(json.dumps(dict(values=values,role='identical archived sparse measured supports; all OmniRe times fitted, original S1/s1front3 split and budgets differ'),indent=2))
    print('TWO_FRAME_SPARSE_DEPTH_CURVES',len(values))
if __name__=='__main__':main()
