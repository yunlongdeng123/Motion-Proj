"""Publish short visual evidence only, with timing and source-pixel checks outside the renderer."""
from perception import *
import subprocess
ff='/root/autodl-tmp/envs/dggt_data_cpu/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
def export(root,target,name,images):
    video=target/f'{name}.mp4'
    args=[ff,'-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1248x240','-r','10','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','16','-g','10','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
    proof=[]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as child:
        for frame in images:
            assert frame.shape==(240,1248,3)
            child.stdin.write(frame.tobytes())
            proof.append(rgbsha(frame))
    assert child.returncode==0
    check=cv2.VideoCapture(str(video))
    assert abs(check.get(cv2.CAP_PROP_FPS)-10)<1e-7
    decoded=0
    while check.read()[0]:decoded+=1
    check.release();assert decoded==len(proof)
    print(name,decoded,video.stat().st_size,flush=True)
    return dict(sha=sha(video),size=video.stat().st_size,frames=decoded,pixel_chain=hashlib.sha256(''.join(proof).encode('ascii')).hexdigest())
def generate(root):
    target=ROOT/('media_'+root.name)
    target.mkdir(exist_ok=False)
    recam=read(HERE/'r2/cases/recam.json')['states'];boxes=read(ROOT/'boxes_r2_recam.json')
    data={};tracks=[]
    def images():
        for j in range(101,151):
            r=recam[j-70];raw=cv2.imread(str(HERE/f'r2/frames/recam/raw{j:03}.png'));assert rgbsha(raw)==r['rgb_sha']
            native=cv2.imread(str(root/f'recam/{j:03}.png'))
            neg=cv2.imread(str(root/f'recam/{j:03}_absent.png'))
            assert all(hashlib.sha256(a.tobytes()).hexdigest()==v['native_rgb_sha'] for a,v in zip(np.hsplit(native,3),r['vision']['views']))
            box=next((d for d in boxes[j-70] if d['cam']==2 and d['track']=='A3'),None)
            tracks.append(None if not box else dict(xyxy=[round(b,1) for b in box['xyxy']],mode=box['via'],score=round(box['score'],4),age=box['age']))
            yield np.hstack([im[:,832:] for im in [native,raw,neg]])
    data['right']=export(root,target,'right',images())
    for case in ['raw','track','track_guard','native_track_guard','track_guard_brake','track_guard_off','track_guard_open']:
        def obs():
            for r in read(root/f'cases/{case}.json')['states']:
                img=cv2.imread(str(root/f"frames/{case}/raw{r['raw']:03}.png"))
                assert rgbsha(img)==r['rgb_sha']
                yield img
        data[case]=export(root,target,case,obs())
    write(ROOT/f'manifest_{root.name}.json',dict(media=data,tracks=tracks,fps=10))
if __name__=='__main__':generate(ROOT/sys.argv[1])
