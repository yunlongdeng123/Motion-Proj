"""Real CUDA official-client equivalence, independently repeated physical protocols."""
import json,os,select,subprocess,sys,time
import numpy as np
from align_common import ROOT,OLD,CODE,write,sha

def wait_gpu():
    quiet=None
    while True:
        ps=subprocess.check_output(['ps','-eo','args'],text=True).splitlines();foreign=[s for s in ps if ' -m motion_proj.worldsim_v9.reference_inference ' in s]
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if not foreign and not apps and free>24000:
            quiet=quiet or time.time()
            if time.time()-quiet>10:return
        else:quiet=None
        write(ROOT/'gpu_wait.json',dict(phase='WAITING_EXISTING_GPU_TASK',foreign_workers=len(foreign),compute_pids=apps,free_mib=free,power_policy='KEEP_ON',updated_unix=time.time()));time.sleep(10)

class Client:
    def __init__(self,kind,mode,out,reference=False):
        out.mkdir(parents=True,exist_ok=False);self.err=(out/'stderr.log').open('w');self.out=out;self.n=0
        env=OLD/('ltf_env' if kind=='ltf' else 'mmlab_env')/'bin/python';script=CODE/'policy_worker.py'
        if reference:script=ROOT.parent/'s1_multiview_a9_20261204/code/bounded_policy_worker.py'
        self.p=subprocess.Popen([str(env),'-Bu',str(script),kind,mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
        try:self.ready=self.read(600);write(out/'ready.json',self.ready)
        except BaseException:self.close();raise
    def read(self,timeout=180):
        if not select.select([self.p.stdout],[],[],timeout)[0]:raise TimeoutError('policy timeout')
        line=self.p.stdout.readline()
        if not line:raise RuntimeError('policy exited: '+str(self.out/'stderr.log'))
        return json.loads(line)
    def act(self,path):
        self.p.stdin.write(json.dumps(dict(path=str(path)))+'\n');self.p.stdin.flush();value=self.read();self.n+=1;write(self.out/f'{self.n:03}.json',value);return value
    def close(self):
        if self.p.poll() is None:
            try:self.p.stdin.write('{"op":"close"}\n');self.p.stdin.flush()
            except (BrokenPipeError,ValueError):pass
            try:self.p.wait(timeout=20)
            except subprocess.TimeoutExpired:self.p.terminate();self.p.wait(timeout=10)
        self.err.close()
def main():
    if '--wait-gpu' in sys.argv:wait_gpu()
    out=ROOT/os.environ.get('ALIGN_ADAPTER_SMOKE_OUT','smoke/adapters');out.mkdir(parents=True,exist_ok=False);paths=sorted((ROOT/'data/packets').glob('*.npz'));rows=[];calls=0
    for model in ['ltf','vad','uniad']:
        runs={}
        for tag,mode,ref in [('reference','author_compatibility',True),('compat','author_compatibility',False),('physical','physical_state',False),('repeat','physical_state',False)]:
            worker=Client(model,mode,out/model/tag,reference=ref);values=[]
            try:
                for p in paths:values.append(worker.act(p));calls+=1
            finally:worker.close()
            runs[tag]=values;print('ADAPTER_GPU',model,tag,calls,flush=True)
        exact=max(float(np.max(abs(np.array(a['trajectory_flu_m'])-np.array(b['trajectory_flu_m'])))) for a,b in zip(runs['reference'],runs['compat']))
        replay=max(float(np.max(abs(np.array(a['trajectory_flu_m'])-np.array(b['trajectory_flu_m'])))) for a,b in zip(runs['physical'],runs['repeat']))
        assert exact<1e-4 and replay<1e-4,(model,exact,replay)
        rows.append(dict(model=model,official_compat_max_plan_m=exact,independent_physical_replay_max_plan_m=replay,packets=len(paths),policy_forwards=4*len(paths)))
        write(out/'progress.json',dict(rows=rows,policy_forwards=calls))
    write(out/'complete.json',dict(status='PASSED',rows=rows,policy_forwards=calls,source_sha256={p.name:sha(p) for p in (ROOT/'code').glob('*.py')},new_training_updates=0));print('ADAPTER_GPU_PASSED',calls,flush=True)
if __name__=='__main__':main()
