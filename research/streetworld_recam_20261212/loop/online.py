"""Shared StreetWorld controller and detector, with the renderer replaced before each decision."""
import fcntl, os, contextlib, tempfile, subprocess, sys, time
from world import *
from run import run
from sensors import Sensors,rgbsha,project_box,iou,torch
class NativeSensors(Sensors):
    def __init__(self,w,dest):
        super().__init__()
        self.w=w;self.dest=dest
        self.output=(dest/'transfer.npy').resolve()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_HOME='/usr/local/cuda-11.8',PATH='/usr/local/cuda-11.8/bin:'+os.environ['PATH'])
        env.pop('PYTHONPATH',None)
        self.p=subprocess.Popen(['/root/autodl-tmp/envs/drivingeditor/bin/python','-Bu','native_worker.py'],
                  env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        ready=self.recv();assert ready['ready'] and ready['checkpoint']==SHA
        self.stats=[];self.probe={}
    def recv(self):
        r=self.p.stdout.readline()
        if not r:raise RuntimeError('renderer exited: '+str(self.p.poll()))
        return json.loads(r)
    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write('{"close":true}\n');self.p.stdin.flush()
        assert self.p.wait(timeout=60)==0
    def render(self,raw,delta,controlled,log,kind,exclude=()):
        motions={v['tag']:pose(v)@np.linalg.inv(pose(log[t])) for t,v in controlled.items() if v['tag'] is not None and t not in exclude}
        request=dict(raw=raw,delta=delta,offset=self.w.P.frames[raw]['map_offset'],motions=motions,
                     allowed=[o['tag'] for t,o in log.items() if o['tag'] and t not in exclude],kind=kind,output=str(self.output))
        self.p.stdin.write(json.dumps(request,default=lambda v:v.tolist())+'\n');self.p.stdin.flush()
        result=self.recv()
        self.stats.append(dict(raw=raw,kind=kind,**result))
        return np.load(self.output),result
    def smoke(self):
        self.w.reset()
        original,report=self.render(70,np.eye(4),self.w.ctrl,self.w.log[70],'rgb')
        altered,d=self.render(70,np.eye(4),self.w.ctrl,self.w.log[70],'rgb',['A9'])
        replay,r=self.render(70,np.eye(4),self.w.ctrl,self.w.log[70],'rgb')
        assert np.array_equal(original,replay) and not np.array_equal(original,altered)
        assert report['views'][1]['controlled_pixels']['10']>100
        assert all(v['controlled_pixels']['10']==0 for v in d['views'])
        self.probe=dict(rgb=rgbsha(original),restored=rgbsha(replay),without_A9=rgbsha(altered),delta_pixels=int(np.any(original!=altered,axis=2).sum()),
                        visible_A9=[[v['controlled_pixels']['10'] for v in frame['views']] for frame in (report,d,r)])
        write(self.dest/'probe.json',self.probe)
    @torch.inference_mode()
    def observe(self,raw,ego,ref,controlled,log,kind='rgb'):
        delta=pose(ego)@np.linalg.inv(pose(ref))
        image,rec=self.render(raw,delta,controlled,log,kind)
        imgs=np.hsplit(image,3)
        with np.load(f'cache/{raw:03}.npz') as data:
            cams=[data[f'K{k}']@np.linalg.inv(delta@data[f'T{k}'])[:3] for k in range(3)]
        diag=[dict(fill=v['native_fraction'],rgb_sha=rgbsha(im),**v) for im,v in zip(imgs,rec['views'])]
        return self.detect(imgs,cams,diag,controlled)

def bind_detector():
    # Reuse exactly the audited detection and association fragment of the CPU pipeline.
    import inspect,textwrap,ast
    source=textwrap.dedent(inspect.getsource(Sensors.observe))
    body=ast.parse(source).body[0].body
    start=next(s.lineno for s in body if isinstance(s,ast.Assign) and getattr(s.targets[0],'id',None)=='tensors')
    fragment='def detect(self,imgs,cams,diag,controlled):\n'+'\n'.join(source.splitlines()[start-1:])
    import sensors
    ns=vars(sensors).copy()
    exec(compile(fragment,'sensors.py:detector','exec'),ns)
    NativeSensors.detect=ns['detect']
def main():
    bind_detector();dest=Path(sys.argv[1]);dest.mkdir(exist_ok=False)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    with (R/'queue/gpu.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
        print('locked',gpu,flush=True); assert int(gpu.split(',')[-1])>24000
        start=time.time();w=World();cam=NativeSensors(w,dest)
        try:
            cam.smoke()
            for c in sys.argv[2:]:
                run(w,cam,c,dest,80)
                write(dest/'render.json',dict(gpu=gpu,step=35000,seconds=time.time()-start,calls=cam.stats,probe=cam.probe,
                    code={p:sha(p) for p in ['online.py','native_worker.py']},training_updates=0,power_actions=0))
        finally:cam.close()
if __name__=='__main__':main()
