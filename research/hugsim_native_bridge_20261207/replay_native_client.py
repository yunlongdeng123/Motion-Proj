"""Cold replay original UniAD FIFO inputs; compare real plans and optional passive tap."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import signal
import shutil
import subprocess
from queue import Queue
from threading import Thread
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('--disable-tap',action='store_true');p.add_argument('--recover-perception',action='store_true')
    a=p.parse_args();source=a.episode.resolve();steps=sorted((source/'trace').glob('step_*.json'))
    assert steps
    dest=ROOT/'replays'/('tap_off_' if a.disable_tap else 'cold_')/str(time.time_ns());dest.mkdir(parents=True)
    for name in ['obs_pipe','plan_pipe']:os.mkfifo(dest/name)
    env=dict(os.environ,HUGSIM_NATIVE_POLICY_CAP_MIB='4096',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    if a.disable_tap:env['HUGSIM_NATIVE_DISABLE_TAP']='1'
    started=time.time();errors=[];hashes=[]
    def exchange(payload):
        with (dest/'obs_pipe').open('wb') as f:f.write(pickle.dumps(payload))
        with (dest/'plan_pipe').open('rb') as f:return pickle.loads(f.read())
    def finish():
        with (dest/'obs_pipe').open('wb') as f:f.write(pickle.dumps('Done'))
    def bounded(function,*args,timeout=120):
        result=Queue()
        def work():
            try:result.put((True,function(*args)))
            except BaseException as error:result.put((False,error))
        Thread(target=work,daemon=True).start();ok,value=result.get(timeout=timeout)
        if not ok:raise value
        return value
    with (dest/'client.log').open('w') as log:
        child=subprocess.Popen(['/bin/bash',str(ROOT/'control/uniad_launch.sh'),'0',str(dest)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for i,path in enumerate(steps):
                row=json.loads(path.read_text());images={}
                for name,meta in row['images'].items():
                    im=cv2.cvtColor(cv2.imread(str(source/meta['path'])),cv2.COLOR_BGR2RGB)
                    assert hashlib.sha256(im.tobytes()).hexdigest()==meta['pixel_sha256']
                    images[name]=im
                plan=bounded(exchange,({'rgb':images},row['input_info']))
                expected=np.asarray(row['original_control']['raw_plan_lidar_right_forward_m'])
                error=float(np.max(abs(np.asarray(plan)-expected)));errors.append(error)
                if not a.disable_tap:
                    fresh=json.loads((dest/'policy'/f'{i:04}.json').read_text());old=json.loads((source/'policy'/f'{i:04}.json').read_text())
                    hashes.append(fresh['tensor_sha256']==old['tensor_sha256'])
                print('REPLAY',i,'plan_max_m',error,flush=True)
            bounded(finish,timeout=30);child.wait(timeout=60)
            assert child.returncode==0 and max(errors)<=1e-6 and all(hashes),(child.returncode,errors,hashes)
            receipt=dict(status='PASSED',source=str(source),path=str(dest),forwards=len(errors),maximum_plan_error_m=max(errors),
                         all_preprocessed_tensors_identical=all(hashes) if hashes else None,passive_tap_enabled=not a.disable_tap,
                         elapsed_wall_s=time.time()-started,neural_history='cold process replay of all real prior observations')
            if a.recover_perception:
                assert not a.disable_tap
                tracks=detections=0
                for path in (dest/'policy').glob('*.json'):
                    d=json.loads(path.read_text());tracks+=len(d.get('tracking',{}).get('scores',[]));detections+=len(d.get('detection',{}).get('scores',[]))
                assert detections>0,(tracks,detections)
                shutil.copytree(dest/'policy',source/'policy_recovered',dirs_exist_ok=True)
                receipt.update(tracking_boxes=tracks,raw_detection_candidates=detections,reason='original tap read nested pts_bbox; actual tracking and detection heads are top-level; old files preserved')
                (source/'perception_recovery_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            (dest/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()


if __name__=='__main__':main()
