"""当前GPU授权队列：环境 -> 真实smoke -> 5K -> 同位姿渲染。"""
from pathlib import Path
import json,os,subprocess,time,traceback
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
ENV=os.environ.copy();ENV.update(CUDA_HOME='/usr/local/cuda-11.8',TORCH_CUDA_ARCH_LIST='8.9',MAX_JOBS='6',
    OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HTTP_PROXY='http://127.0.0.1:33851',HTTPS_PROXY='http://127.0.0.1:33851')
ENV['PATH']=str(ROOT/'env/bin')+':/root/autodl-tmp/envs/drivingeditor/bin:/usr/local/cuda-11.8/bin:'+ENV['PATH']
def state(phase,**kw):
    value=dict(phase=phase,updated_unix=time.time(),keep_on=True,**kw)
    tmp=ROOT/'state.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(ROOT/'state.json')
def run(stage,args):
    state(stage,command=args)
    with (ROOT/(stage.lower()+'.log')).open('x') as log:
        child=subprocess.Popen([str(ROOT/'env/bin/python'),'-u']+args,cwd=ROOT/'vendor/drivestudio',
            env=ENV,stdout=log,stderr=subprocess.STDOUT)
        state(stage,child_pid=child.pid,command=args)
        code=child.wait()
    assert code==0,(stage,code)
def main():
    state('WAIT_CUDA_ENVIRONMENT')
    start=time.time()
    while True:
        log=(ROOT/'cuda_environment.log').read_text(errors='replace')
        if 'CUDA_ENVIRONMENT_FORWARD_BACKWARD_READY' in log:break
        pid=json.loads((ROOT/'environment_build_state.json').read_text())['build_pid']
        proc=Path('/proc/'+str(pid))
        alive=proc.exists() and (proc/'stat').read_text().split()[2]!='Z'
        assert alive,'native environment failed; inspect cuda_environment.log'
        assert time.time()-start<2700,'environment compilation timeout; preserve objects'
        time.sleep(2)
    run('GPU_SMOKE_R2',[str(ROOT/'ops/gpu_engine.py'),'smoke','--output',str(ROOT/'runs/smoke_r2'),'--resume',str(ROOT/'runs/smoke_r1/recovery_input.pt')])
    assert (ROOT/'gpu_smoke_passed.json').exists()
    run('GPU_FORMAL_TO_5K_R1',[str(ROOT/'ops/gpu_engine.py'),'formal','--output',str(ROOT/'runs/formal_r1'),'--stop-index','5000'])
    run('RENDER_5K_NATIVE_R1',[str(ROOT/'ops/render_queries.py'),'--checkpoint',str(ROOT/'runs/formal_r1/full_005000.pt'),
        '--output',str(ROOT/'renders/5k_native')])
    state('STAGE5K_DONE_KEEP_ON',next_action='inspect real renders, then continue frozen40K contract')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        state('FAILED_ENGINEERING',error=str(e),traceback=traceback.format_exc());raise
