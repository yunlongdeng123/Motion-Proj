"""GPU smoke, exact case recovery and four formal key40 comparisons; KEEP_ON."""
from pathlib import Path
import json,subprocess,time,os,hashlib
ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
def write(x):
 x.update(keep_on=True,power_actions=0,updated_unix=time.time());p=ROOT/'gpu_state.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def run(name,offset,stage='engineering',restore=None):
 cmd=[str(ROOT/'env/bin/python'),'-u',str(ROOT/'ops/run_recam_gpuclip.py'),'--name',name,'--offset',str(offset),'--stage',stage]
 if restore:cmd+=['--restore',restore]
 env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
 with (ROOT/'checks'/(name+'.log')).open('x') as f:
  p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env);write(dict(phase=stage,case=name,child_pid=p.pid))
  code=p.wait()
 assert code==0,(name,code)
 return json.loads((ROOT/'runs'/name/'complete.json').read_text())
def main():
 write(dict(phase='WAIT_NATIVE_CONDITIONS'))
 while not (ROOT/'prepared/conditions/recam/render_complete.json').exists():
  pid=json.loads((ROOT/'checks/gpu_render_active.json').read_text())['pid']
  proc=Path('/proc/'+str(pid)+'/stat');assert proc.exists() and proc.read_text().split()[2]!='Z','condition render failed'
  time.sleep(5)
 a=run('smoke_a_right+1',1);b=run('smoke_b_restore_right+1',1,restore='smoke_a_right+1')
 assert a['all_frame_rgb_sha256']==b['all_frame_rgb_sha256'],'cold restored sampling changed output'
 c=run('smoke_c_next_right-1',-1)
 total=sum(x['real_gpu_seconds'] for x in [a,b,c]);names=['smoke_a_right+1','smoke_b_restore_right+1','smoke_c_next_right-1']
 while total<600:
  name='smoke_repeat_'+str(len(names));x=run(name,1,restore='smoke_a_right+1')
  assert x['all_frame_rgb_sha256']==a['all_frame_rgb_sha256'];total+=x['real_gpu_seconds'];names.append(name)
 gate={k:a[k] for k in ['source_sha256','model_sha256','runner_sha256','route_contract_sha256','gpu_uuid']}
 conditions={f'right{x:+g}':hashlib.sha256((ROOT/f'prepared/conditions/recam/right{x:+g}/context.mp4').read_bytes()).hexdigest() for x in [-1,1,-2,2]}
 gate.update(status='PASSED',real_gpu_seconds=total,cold_replay_passed=True,next_case_entry_passed=True,
             finite_output_passed=True,output_decode_passed=True,condition_sha256=conditions,engineering_cases=names)
 (ROOT/'checks/gpu_smoke_passed.json').write_text(json.dumps(gate,indent=2))
 results=[]
 for offset in [-1,1,-2,2]:results.append(run(f'formal_right{offset:+g}',offset,stage='formal'))
 write(dict(phase='GPU_COMPARISON_COMPLETE',formal_cases=4,formal_evaluation_frames=160,engineering_gpu_seconds=total,results=[x['case'] for x in results]))
if __name__=='__main__':
 try:main()
 except Exception as e:write(dict(phase='FAILED_PRESERVE_LOGS',error=str(e)));raise
