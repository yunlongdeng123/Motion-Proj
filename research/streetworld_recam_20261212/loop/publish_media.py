"""Publish only compressed review strips, one paired video and compact display telemetry."""
from prepare import *
import subprocess, sys, os
def compact(s,origin,extra):
    rows=s['agents']
    def pos(a):
        return [round(a['x']-origin[0],3),round(a['y']-origin[1],3),round(a['yaw'],4),round(a['length'],2),round(a['width'],2),round(a['v'],3)]
    d={v['id']:pos(v) for v in rows if v['id'] in ('A9','A3','rear','A20','A7') or (abs(v['x']-origin[0])<32 and abs(v['y']-origin[1])<8)}
    d.update(ego=pos(s['ego']),ref=pos(s['ref_ego']))
    return dict(r=s['raw'],p=d,g=round(s['lead_gap_m'],3),a=round(s.get('actions',{}).get('ego',{}).get('a',0),3),obs=s['occupied_centres'],
           lidar=extra['lead_rays'],cells=extra['lead_cells'],valid=s['feasible'],hit=s['collision'],m=[round(v['fill']*100,2) for v in s['vision']['views']],
           det=[[o['cam'],*[round(x) for x in o['xyxy']],round(o['score'],2),o['track']]for o in s['vision']['detections']])
def publish(dest):
    out=dest/'review';out.mkdir(exist_ok=False)
    ff=str(next((J/'NovelView_video_priors_20261209/env/lib').glob('*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux*')))
    data={};cv2.setNumThreads(1)
    aux=read(dest/'labels/index.json')
    for fp in sorted((dest/'cases').glob('*.json')):
        d=read(fp);case=d['case_id'];rows=d['states']
        origin=[rows[0]['ego'][key] for key in ['x','y']]
        data[case]=[compact(s,origin,v) for s,v in zip(rows,aux[case])]
        for i in range(0,len(rows),9):
            im=np.vstack([cv2.imread(str(dest/f"frames/{case}/raw{s['raw']:03d}.png")) for s in rows[i:i+9]])
            p=out/f'{case}-{i//9}.webp'
            assert cv2.imwrite(str(p),im,[cv2.IMWRITE_WEBP_QUALITY,84])
            back=cv2.imread(str(p));assert back.shape==im.shape and cv2.absdiff(im,back).mean()<6.
    if 'brake' in data:
        n=min(len(data[k]) for k in ['recam','brake'])
        cmd=[ff,'-v','error','-nostdin','-threads','2']
        for k in ['recam','brake']:cmd+=['-framerate','10','-start_number','70','-i',str(dest/f'frames/{k}/raw%03d.png')]
        movie=out/'paired.mp4'
        subprocess.run(cmd+['-filter_complex','vstack=inputs=2:shortest=1','-frames:v',str(n),'-c:v','libx264','-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],check=True)
        cap=cv2.VideoCapture(str(movie));assert abs(cap.get(cv2.CAP_PROP_FPS)-10)<1e-6
        for i in range(n):
            ok,f=cap.read();assert ok and f.shape==(480,1248,3)
            for j,k in enumerate(['recam','brake']):
                orig=cv2.imread(str(dest/f'frames/{k}/raw{70+i:03d}.png'))
                assert cv2.absdiff(orig,f[j*240:j*240+240]).mean()<9.
        assert not cap.read()[0];cap.release()
    write(out/'scenes.json',data)
    for p in ['labels.json','diagnostic.json']:
        (out/p).write_bytes((dest/p).read_bytes())
    if (dest/'render.json').exists():
        d=read(dest/'render.json')
        write(out/'gpu.json',dict(code=d['code'],calls=d['calls'][-1]['calls'],source_checks=d['calls'][-1]['source_checks'],
            peak_reserved=max(row['reserved'] for row in d['calls']),seconds=d['seconds'],probe=d['probe'],training_updates=d['training_updates']))
    entries={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in out.iterdir()}
    write(out/'sha.json',entries)
    print('published',len(entries),sum(e['bytes'] for e in entries.values()),sha(out/'sha.json'))
if __name__=='__main__':publish(Path(sys.argv[1]))
