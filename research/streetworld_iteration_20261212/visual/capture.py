"""Exact replays plus paired removals. No new training or data extraction."""
from online import *
import hashlib
ROOT=Path(__file__).resolve().parent
os.chdir(HERE)
class Camera(NativeSensors):
    def __init__(self,w,dest):
        Sensors.__init__(self);self.w=w;self.dest=dest
        self.output=dest/'transfer.npy'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_HOME='/usr/local/cuda-11.8',PATH='/usr/local/cuda-11.8/bin:'+os.environ['PATH'])
        env.pop('PYTHONPATH',None)
        self.p=subprocess.Popen(['/root/autodl-tmp/envs/drivingeditor/bin/python','-Bu',str(ROOT/'render_service.py')],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        ready=self.recv();assert ready['ready'] and ready['checkpoint']==SHA
        self.stats=[];self.probe={}
def capture(w,cam,case):
    data=read(f'r2/cases/{case}.json')
    dest=cam.dest/case;dest.mkdir()
    counts=dict(views=0,removed=0)
    for s in data['states']:
        raw=s['raw'];D=pose(s['ego'])@np.linalg.inv(pose(s['ref_ego']))
        actors={o['id']:o for o in s['agents'] if o['id'] in s['controlled']}
        frame,info=cam.render(raw,D,actors,w.log[raw],'rgb')
        native=np.load(cam.dest/'native.npy');owner=np.load(cam.dest/'owner.npy')
        assert rgbsha(frame)==s['rgb_sha'],raw
        assert all(hashlib.sha256(im.tobytes()).hexdigest()==v['native_rgb_sha'] for im,v in zip(np.hsplit(native,3),s['vision']['views'])),raw
        counts['views']+=3
        p=dest/f'{raw:03}'
        assert cv2.imwrite(str(p)+'.png',native)
        assert cv2.imwrite(str(p)+'_id.png',owner)
        if case=='recam' and 101<=raw<=150:
            altered,report=cam.render(raw,D,actors,w.log[raw],'rgb',['A3'])
            assert all(v['controlled_pixels']['4']==0 for v in report['views'])
            assert not np.array_equal(frame,altered)
            assert cv2.imwrite(str(p)+'_absent.png',altered)
            counts['removed']+=1
        if raw%10==0:print(case,raw,counts,time.ctime(),flush=True)
    return counts
def guarded(task,name):
    with (R/'queue/gpu.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
        print('locked',gpu,time.ctime(),flush=True);assert int(gpu.split(',')[-1])>24000
        start=time.time();dest=ROOT/name;dest.mkdir(exist_ok=False)
        bind_detector();w=World();cam=Camera(w,dest)
        try:
            cam.smoke()
            report=task(w,cam)
            write(dest/'receipt.json',dict(gpu=gpu,seconds=time.time()-start,source={p.name:sha(p) for p in [HERE/'native_worker.py',HERE/'online.py',ROOT/'capture.py',ROOT/'render_service.py']},
                calls=cam.stats[-1]['calls'],peak_reserved=max(c['reserved'] for c in cam.stats),source_checked=cam.stats[-1]['source_checks'],step=35000,probe=cam.probe,report=report))
        finally:cam.close()
if __name__=='__main__':guarded(lambda w,cam:{c:capture(w,cam,c) for c in sys.argv[2:]},sys.argv[1])
