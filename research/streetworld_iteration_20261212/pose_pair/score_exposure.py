"""Sensitivity to actor timestamp choice with cameras, source and policy fixed."""
from actions import *
def alt(i):
    with np.load(W/'exposure_frames'/f'{i:03d}.npz') as z:
        return {k:z[k] for k in z.files}
def main():
    det=live.Sensors();live.torch.set_num_threads(2)
    geo,_=setup();branch=['native','recam','surface']
    data={m:[] for m in branch}
    hist={m:live.Bridge() for m in branch}
    counts={m:dict(psnr=[],mae=[],L1_to_previous=[],A9=[],A3=[]) for m in branch}
    for i in Q:
        d=alt(i);old=frozen(i);truth=real(i)
        for name in branch:
            im=images(i,name,d)
            ds=hist[name].update(im,live.predictions(det.net,im))
            data[name].append(dict(raw=i,sha=live.rgbsha(np.hstack(im)),det=ds))
            if i==70:continue
            c=counts[name];c['psnr'].extend([cv2.PSNR(x,y) for x,y in zip(im,truth)])
            error=abs(im.astype('f')-truth)
            c['mae'].append(error.mean())
            c['L1_to_previous'].append(abs(im.astype('f')-images(i,name,old)).mean())
            for g,tag in [('A9',10),('A3',4)]:
                ids=d['tag']==tag
                c[g].append([np.sum(np.square(error[ids]),dtype='d'),np.sum(ids)*3])
        if i%10==0:print(i,time.ctime(),flush=True)
    report={}
    ref_rows=read(W/'observations/actual.json')['data']
    lr=scoring_labels(ref_rows,geo)
    for name,rows in data.items():
        c=counts[name]
        summary={k:np.mean(v) for k,v in c.items() if k not in ('A9','A3')}
        for g in ('A9','A3'):
            x,y=np.sum(c[g],0);summary[g+'_db']=10*np.log10(255*255*y/x)
        labels=scoring_labels(rows,geo)
        for p,policy in [('base',live.Driver),('guarded',live.QueueDriver)]:
            x=replay(policy,rows,geo,0)
            y=replay(policy,ref_rows,geo,0)
            pairs=[compare(a,b,l,r) for a,b,l,r in zip(x,y,labels,lr)][1:]
            summary[p]=reduce(pairs)
        report[name]=summary
        print(name,summary['psnr'],summary['mae'],summary['base']['a'],summary['guarded']['a'],summary['guarded']['gap'],summary['guarded']['side_change'])
    write(W/'tmp/exposure_observed.json',data)
    write(W/'exposure_scores.json',dict(geometry=read(W/'exposure_render.json')['geometry'],results=report))
    assert not live.torch.cuda.is_initialized()
if __name__=='__main__':main()
