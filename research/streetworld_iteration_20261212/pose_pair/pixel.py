from images import *
import sys,collections,itertools
def assess(modes):
    geo,summary=setup()
    def blank():return np.zeros(6,'d')
    a=collections.defaultdict(blank)
    prev={};seen=set();dedup=[]
    for i in Q:
        d=frozen(i);truth=real(i)
        pred={m:images(i,m,d) for m in modes}
        for k,c in enumerate(CAMS):
            q=geo[i]['cams'][k];bin_=distance_group(q['dist'])
            bucket=math.floor(q['dist'])
            new=(k,bucket) not in seen
            if new:seen.add((k,bucket));dedup.append([k,i,bucket])
            g=d['group'][k];tag=d['tag'][k]
            groups=['all','bin_'+bin_,c]
            if new:groups+=['one_per_meter']
            if i>70:groups+=['nonanchor']
            if i<101:groups+=['first31']
            else:groups+=['last50']
            occlusions={'supported':g==0,'hidden_in_anchor':g==1,'owner_mismatch':g==2,'depth_mismatch':g==3,'out_of_bounds':g==4,'foreground':tag!=0,'vehicle_A9':tag==10,'vehicle_A3':tag==4,'static':tag==0}
            if i>70:assert np.array_equal(d['native'][k][g!=0],d['recam'][k][g!=0])
            gt=truth[k].astype('f')
            for name,ims in pred.items():
                err=ims[k].astype('f')-gt
                temporal=None if i==70 else np.abs(err-prev[name,k]);prev[name,k]=err
                n=err.size;sse=(err*err).sum(dtype='d');sae=np.abs(err).sum(dtype='d')
                stats=np.array([n,sse,sae,cv2.PSNR(ims[k],truth[k]),1,0 if temporal is None else temporal.mean()])
                for x in groups:a[(name,x)]+=stats
                if i>70:
                    sq=np.sum(err*err,2);ab=np.sum(abs(err),2)
                    for key,mask in occlusions.items():
                        n=3*int(mask.sum())
                        if n:a[(name,'region_'+key)][:3]+=np.array([n,sq[mask].sum(dtype='d'),ab[mask].sum(dtype='d')])
        if i%20==0:print('pixel',i,flush=True)
    out={m:{} for m in modes}
    for (m,key),(n,sse,sae,ps,t,delta) in a.items():
        p=out[m][key]=dict(pixels=int(n/3),pooled_psnr_db=10*math.log10(255*255*n/sse),mae_255=sae/n)
        if t:
            t0={'all':3,'anchor':3,'bin_anchor':3,'one_per_meter':3,'first31':3,**{k:1 for k in CAMS}}.get(key,0)
            p.update(views=int(t),mean_psnr_db=ps/t,temporal_residual_mae_255=delta/(t-t0) if t>t0 and key!='one_per_meter' else None)
    return dict(results=out,one_per_meter=dedup,nonanchor_pixels=80*3*240*416)
if __name__=='__main__':
    result=assess(sys.argv[2:]);write(W/(sys.argv[1]+'.json'),result)
    for mode,rows in result['results'].items():print(mode,rows['all'],rows['nonanchor'],flush=True)
