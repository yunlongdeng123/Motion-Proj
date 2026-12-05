"""All three real model/render/control loops, same-history paired steering forks."""
import argparse,json,subprocess,time
import numpy as np
from align_common import ROOT,CODE,write
def main():
    p=argparse.ArgumentParser();p.add_argument('--service',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);rows=[]
    while not __import__('pathlib').Path(a.service).exists():time.sleep(2)
    for model in ['ltf','vad','uniad']:
        results={}
        for case in ['native','pulse']:
            target=out/model/case;cmd=[str(ROOT/'env/bin/python'),'-Bu',str(CODE/'run_episode.py'),'--backend','s1','--model',model,'--traffic','reactive','--case',case,'--duration','1.5','--smoke','--renderer-service',a.service,'--output',str(target)]
            subprocess.run(cmd,check=True);results[case]=json.loads((target/'episode.json').read_text())
        left,right=[results[k]['rows'] for k in ['native','pulse']];assert len(left)==len(right)==3;assert left[0]['input_sha256']==right[0]['input_sha256'] and left[1]['input_sha256']==right[1]['input_sha256'];assert left[2]['input_sha256']!=right[2]['input_sha256'];assert not np.array_equal(left[2]['ego_pose_world'],right[2]['ego_pose_world']);rows.append(dict(model=model,steps=3,prefix_exact=True,next_observation_feedback=True,policy_forwards=sum(v['policy_forwards'] for v in results.values()),render_repeat_max_8bit=max(results['native']['repeat_pixel_errors']+results['pulse']['repeat_pixel_errors'])))
        write(out/'progress.json',dict(rows=rows))
    write(out/'complete.json',dict(status='PASSED',rows=rows,policy_forwards=sum(r['policy_forwards'] for r in rows)));print('NATIVE_SMOKE_SUITE_PASSED',flush=True)
if __name__=='__main__':main()
