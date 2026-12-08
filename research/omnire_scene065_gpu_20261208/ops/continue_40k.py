"""5K全视角导出后精确接续官方40K合同，实例保持开机。"""
from pathlib import Path
import json,sys,time,traceback
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'))
from run_queue import run,state
try:
    start=time.time()
    while not (ROOT/'renders/5k_native_r2/render_complete.json').exists():
        assert time.time()-start<1800,'5K render wait exceeded; inspect retry log'
        time.sleep(2)
    render=json.loads((ROOT/'renders/5k_native_r2/render_complete.json').read_text());assert len(render['views'])==378
    run('READINESS_BINDING_AFTER_RENDER_GUARD_FIX',[str(ROOT/'ops/finalize_smoke_readiness.py')])
    run('GPU_FORMAL_CONTINUE_40K_R1',[str(ROOT/'ops/gpu_engine.py'),'formal',
        '--resume',str(ROOT/'runs/formal_r1/full_005000.pt'),'--output',str(ROOT/'runs/formal_continue_40k')])
    run('RENDER_40K_NATIVE_R1',[str(ROOT/'ops/render_queries.py'),
        '--checkpoint',str(ROOT/'runs/formal_continue_40k/full_040000.pt'),'--output',str(ROOT/'renders/40k_native')])
    state('NATIVE40K_AND_RENDER_DONE_KEEP_ON',next_action='CPU analysis, artifact retrieval, report and Git delivery')
except BaseException as e:
    state('FAILED_ENGINEERING',error=str(e),traceback=traceback.format_exc());raise
