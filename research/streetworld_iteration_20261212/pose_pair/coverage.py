"""Quantify missing identity coverage and separate it from occlusion-proxy partitions."""
from actions import *
from collections import Counter
def main():
    geo,_=setup()
    totals=Counter();unknown_area=0;area_by_id=Counter();vis_counts=Counter()
    region=Counter()
    den=Counter();stats={m:Counter() for m in ['native','recam','surface']}
    unknown_obs=0;appearance_differences=0
    rosters=Counter()
    for i in Q:
        r=geo[i];d=frozen(i);real_images=real(i)
        labels=live.boxes_for(r['actors'].values(),[z['K']@np.linalg.inv(z['T'])[:3] for z in r['cams']])
        predicted={m:images(i,m,d) for m in stats}
        all_unknown=False
        for k,camera in enumerate(labels):
            missed=np.zeros((240,416),'u1')
            for idx in r['unsupported']:
                key='A'+str(idx)
                if key not in camera:continue
                rect=camera[key]
                x0,y0=np.floor(rect[:2]).astype(int);x1,y1=np.ceil(rect[2:]).astype(int)
                missed[y0:y1,x0:x1]=1;area_by_id[key]+=int((x1-x0)*(y1-y0))
                vis_counts[key]+=1
                all_unknown=True
            if i==70:continue
            g=d['group'][k];tag=d['tag'][k];valid=g==0
            if missed.any():unknown_obs+=1
            dist=distance_group(r['cams'][k]['dist'])
            totals[dist]+=g.size;region[dist]+=int(valid.sum())
            unknown_area+=int(missed.sum())
            er={name:np.sum(np.square(ims[k].astype('f')-real_images[k]),axis=-1) for name,ims in predicted.items()}
            for label,idx in [('clear_of_unmodeled_boxes',missed==0),('unsupported_box_envelopes',missed!=0),('moving_valid',(tag!=0)&valid),('static_valid',(tag==0)&valid)]:
                den[label]+=int(np.count_nonzero(idx))*3
                for m,sq in er.items():stats[m][label]+=float(np.sum(sq[idx],dtype='d'))
            appearance_differences+=int(np.any(predicted['recam'][k][~valid]!=predicted['native'][k][~valid]))
        if i>70:rosters['envelope_present' if all_unknown else 'envelope_absent']+=1
    assert not appearance_differences
    psnr={m:{k:10*math.log10(255*255*den[k]/v) for k,v in s.items()} for m,s in stats.items()}
    result=dict(projected_camera_boxes_81=dict(vis_counts),nonanchor_view_count=240,nonanchor_views_unmodeled=unknown_obs,
          nonanchor_states=dict(rosters),nonanchor_unmodeled_box_area_fraction=unknown_area/(240*416*240),
          accepted_reprojection_by_bin={k:region[k]/v for k,v in totals.items()},region_psnr=psnr,
          on_rejected_pixels_native_equals_recam=True,region_npix={k:v//3 for k,v in den.items()})
    print(result);write(W/'coverage.json',result)
if __name__=='__main__':main()
