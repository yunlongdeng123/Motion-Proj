"""Independent pixel-domain audit without cv2.PSNR."""
from inputs import *
def validate():
    ds=Dataset();out={}
    for cam in CAMS:
        by_frame=[]
        for i in range(199):
            source=ds.image(i,cam,'actual')
            s=ds.image(i,cam,'s1');r=ds.image(i,cam,'recam')
            half=np.rint((s.astype('float32')+r)*.5).astype('uint8')
            assert np.array_equal(half,ds.image(i,cam,'mix'))
            values={}
            for name,im in [('s1',s),('recam',r),('mix',half)]:
                diff=im.astype('int32')-source
                mse=np.mean(diff*diff,dtype='float64')
                values[name]=10*np.log10(255*255/mse)
            by_frame.append(values)
        out[cam]={}
        for a,b in [(0,99),(99,199),(0,199)]:
            rows=by_frame[a:b]
            out[cam][f'{a}-{b-1}']={name:float(np.mean([q[name] for q in rows])) for name in ['s1','recam','mix']}
            out[cam][f'{a}-{b-1}']['better_than_recam']=sum(q['mix']>q['recam'] for q in rows)
    measured=read(W/'appearance.json')
    for name in ['s1','recam','mix']:
        avg=np.mean([out[c]['0-198'][name] for c in CAMS])
        assert abs(measured[name]['psnr_db']-avg)<1e-6
    write(W/'independent_image_audit.json',out)
if __name__=='__main__':validate()
