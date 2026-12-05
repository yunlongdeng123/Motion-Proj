"""Durable same-scene factorial evaluation with a persistent renderer per backend."""
import argparse,json,os,socket,subprocess,time
from pathlib import Path
import numpy as np
from align_common import ROOT,CODE,write
from physics import PhysicalWorld
from score import official

def close_service(path):
    if not path.exists():return
    v=json.loads(path.read_text())
    with socket.create_connection((v['host'],v['port']),timeout=10) as s:s.sendall((json.dumps(dict(op='close',token=v['token']))+'\n').encode());s.recv(4096)

def main():
    p=argparse.ArgumentParser();p.add_argument('--backends',nargs='+',default=['s1','multiview','hugsim']);p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);world=PhysicalWorld();rows=[]
    for backend in a.backends:
        service=out/backend/'service';service.parent.mkdir(parents=True,exist_ok=True);log=(service.parent/'service.log').open('w');proc=subprocess.Popen([str(ROOT/'env/bin/python'),'-Bu',str(CODE/'renderer_service.py'),'--backend',backend,'--output',str(service)],stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.time()+600
            while not (service/'ready.json').exists():
                if proc.poll() is not None:raise RuntimeError(str(service.parent/'service.log'))
                if time.time()>deadline:raise TimeoutError('renderer startup')
                time.sleep(2)
            for model in ['ltf','vad','uniad']:
                for traffic in (['reactive'] if a.smoke else ['replay','reactive']):
                    for case in ['native','delete_a9','move_a9','pulse']:
                        dest=out/backend/model/traffic/case;cmd=[str(ROOT/'env/bin/python'),'-Bu',str(CODE/'run_episode.py'),'--backend',backend,'--model',model,'--traffic',traffic,'--case',case,'--duration','1.5' if a.smoke else '6','--renderer-service',str(service/'ready.json'),'--output',str(dest)]
                        cmd+=['--start','10.4' if a.smoke else '3.4']
                        if a.smoke:cmd.append('--smoke')
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        with (dest.parent/(case+'.log')).open('w') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
                        e=json.loads((dest/'episode.json').read_text());score=official(e['score_data'],world.ground_xyz+world.origin,world.obstacles+world.origin);write(dest/'official_score.json',score);rows.append(dict(backend=backend,model=model,traffic=traffic,case=case,path=str(dest.relative_to(ROOT)),policy_forwards=e['policy_forwards'],duration_s=e['duration_s'],end_reason=e['end_reason'],official_score=score,controlled_tracks=e['controlled_tracks']));write(out/'progress.json',dict(episodes=len(rows),rows=rows))
                        print('MATRIX_EPISODE',backend,model,traffic,case,e['duration_s'],flush=True)
            if a.smoke:
                for model in ['ltf','vad','uniad']:
                    r=[json.loads((out/backend/model/'reactive'/case/'episode.json').read_text()) for case in ['native','pulse']];x,y=[v['rows'] for v in r];assert len(x)==len(y)==3 and x[0]['input_sha256']==y[0]['input_sha256'] and x[1]['input_sha256']==y[1]['input_sha256'] and x[2]['input_sha256']!=y[2]['input_sha256']
        finally:
            try:close_service(service/'ready.json')
            finally:
                try:proc.wait(timeout=40)
                except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
                log.close()
    write(out/'complete.json',dict(status='PASSED' if a.smoke else 'COMPLETE',rows=rows,episodes=len(rows),policy_forwards=sum(r['policy_forwards'] for r in rows),matrix='front3 matched MV/HUGSIM48; original S1 additional24',power_policy='KEEP_ON'))
if __name__=='__main__':main()
