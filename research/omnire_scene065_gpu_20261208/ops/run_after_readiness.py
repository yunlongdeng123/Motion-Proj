from pathlib import Path
import sys,time,traceback,json,subprocess
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'))
from run_queue import run,state,ENV
try:
    state('VERIFY_NATIVE_NUMERICAL_REPETITION')
    start=time.time()
    while not (ROOT/'fixed_payload_repeat.json').exists():
        assert time.time()-start<1200,'fixed-input native probe timeout'
        time.sleep(2)
    run('NATIVE_READINESS_VERIFICATION_R2',[str(ROOT/'ops/finalize_smoke_readiness.py')])
    run('GPU_FORMAL_TO_5K_R1',[str(ROOT/'ops/gpu_engine.py'),'formal','--output',str(ROOT/'runs/formal_r1'),'--stop-index','5000'])
    run('RENDER_5K_NATIVE_R1',[str(ROOT/'ops/render_queries.py'),'--checkpoint',str(ROOT/'runs/formal_r1/full_005000.pt'),'--output',str(ROOT/'renders/5k_native')])
    state('STAGE5K_DONE_KEEP_ON',next_action='inspect same-pose renders, then continue frozen40K contract')
except BaseException as e:
    state('FAILED_ENGINEERING',error=str(e),traceback=traceback.format_exc());raise
