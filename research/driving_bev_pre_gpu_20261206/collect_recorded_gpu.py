"""Bounded GPU capture on existing observations; no scene render or new rollout."""
import hashlib,json,os,select,subprocess,time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
ALIGN=Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206')
OLD=Path('/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    import cv2
    out=ROOT/'recorded_capture'/('run_'+str(time.time_ns()));out.mkdir(parents=True)
    baseline=ALIGN/'closed_loop/formal_r1/multiview/uniad/reactive/native'
    episode=json.loads((baseline/'episode.json').read_text())
    env=dict(os.environ,ALIGN_ROOT=str(ALIGN),DRIVING_RAW=str(ALIGN),DRIVING_POLICY_CAP_MIB='3072',
             PYTHONPATH=str(ROOT),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    log=(out/'worker.log').open('w')
    worker=subprocess.Popen([str(OLD/'mmlab_env/bin/python'),'-Bu',str(ROOT/'policy_capture_worker.py'),'uniad','physical_state'],
        cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
    write(out/'launch.json',dict(pid=worker.pid,cap_mib=3072,source_episode=str(baseline/'episode.json'),
        source_episode_sha256=hashlib.sha256((baseline/'episode.json').read_bytes()).hexdigest(),
        mode='recorded_inputs_gpu_capture_only',new_rollout=False,reconstruction_changes=0))
    def free_mib():
        return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    def receive(timeout=600):
        deadline=time.time()+timeout;last=0
        while time.time()<deadline:
            if time.time()-last>1.:
                last=time.time()
                if free_mib()<8192:raise RuntimeError('GPU reserve below8GiB; exit own capture to protect preceding task')
            if select.select([worker.stdout],[],[],.2)[0]:
                line=worker.stdout.readline()
                if not line:raise RuntimeError('capture worker exited; see worker.log')
                return json.loads(line)
            if worker.poll() is not None:raise RuntimeError('capture worker exited; see worker.log')
        raise TimeoutError('capture worker timeout')
    responses=[]
    try:
        ready=receive();assert ready['cap_mib']==3072;write(out/'ready.json',ready)
        with np.load(baseline/'packet_000.npz') as f:
            rear={k:np.zeros_like(f[k]) for k in f.files if k.startswith('CAM_BACK')}
        packets=[]
        for i,warm in enumerate(episode['warmup']):
            images={k:cv2.cvtColor(cv2.imread(str(ALIGN/p)),cv2.COLOR_BGR2RGB) for k,p in warm['image_files'].items()}
            p=out/f'warm_{i}.npz';np.savez(p,info=json.dumps(warm['input_info']),**images,**rear)
            packets.append((p,warm['policy'],'warmup',i))
        packets += [(baseline/f'packet_{i:03}.npz',row['policy'],'live',i) for i,row in enumerate(episode['rows'])]
        for p,old,phase,i in packets:
            worker.stdin.write(json.dumps(dict(path=str(p)))+'\n');worker.stdin.flush();value=receive(180)
            write(out/f'raw_{phase}_{i:03}.json', value)
            assert value['perception']['available'] and not value['perception'].get('fabricated',False)
            difference=float(np.max(abs(np.asarray(value['trajectory_flu_m'])-np.asarray(old['trajectory_flu_m']))))
            responses.append(dict(phase=phase,index=i,plan_difference_from_archived_m=difference,response=value))
            write(out/f'{phase}_{i:03}.json',responses[-1]);write(out/'progress.json',dict(completed=len(responses),total=len(packets),worker_pid=worker.pid))
        result=dict(status='COMPLETE',mode='recorded_inputs_gpu_capture_only',source_episode=str(baseline/'episode.json'),
                    forward_calls=len(responses),live_frames=len(episode['rows']),cap_mib=3072,
                    max_plan_difference_m=max(r['plan_difference_from_archived_m'] for r in responses),
                    max_tensor_allocation_mib=max(r['response']['memory_peak_mib'] for r in responses),
                    live_detections=sum(len(r['response']['perception']['boxes']) for r in responses if r['phase']=='live'),
                    live_detection_head_boxes=sum(len(r['response']['perception'].get('detection_boxes',[])) for r in responses if r['phase']=='live'),
                    new_rollout=False,reconstruction_changes=0,worker_pid=worker.pid)
        write(out/'complete.json',result);write(ROOT/'recorded_capture/latest.json',dict(result,path=str(out)));print(json.dumps(result),flush=True)
    except Exception as error:
        write(out/'failure.json',dict(error=repr(error),completed=len(responses),new_rollout=False));raise
    finally:
        if worker.poll() is None:
            try:worker.stdin.write('{"op":"close"}\n');worker.stdin.flush();worker.wait(timeout=15)
            except Exception:worker.kill();worker.wait()
        log.close()


if __name__=='__main__':main()
