"""Complete native rendering diagnostics and true-frame videos after40K."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback,zipfile
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'))
from run_queue import ENV
def state(phase,**kw):
    p=ROOT/'postprocess_state.json';p.write_text(json.dumps(dict(phase=phase,updated_unix=time.time(),keep_on=True,**kw),indent=2)+'\n')
def run(label,args):
    with (ROOT/(label+'.log')).open('x') as log:
        p=subprocess.Popen([str(ROOT/'env/bin/python'),'-u',str(ROOT/'ops'/args[0])]+args[1:],env=ENV,cwd=ROOT/'vendor/drivestudio',stdout=log,stderr=subprocess.STDOUT)
        state(label,child_pid=p.pid);assert p.wait()==0,label
try:
    state('WAIT_NATIVE40K_AND_SAME_POSE_RENDER')
    while True:
        value=json.loads((ROOT/'state.json').read_text())
        if value['phase']=='NATIVE40K_AND_RENDER_DONE_KEEP_ON':break
        assert value['phase']!='FAILED_ENGINEERING','main queue failed; preserve work and diagnose'
        time.sleep(10)
    run('measure_depth_40k',['measure_depth.py','--source','40k_native','--stage','40k'])
    run('prepare_diagnostics_40k',['prepare_diagnostics.py','--source','40k_native','--stage','40k'])
    run('package_views_40k',['package_views.py','--source',str(ROOT/'renders/40k_native'),'--output','views_40k_display.zip'])
    run('render_sequence_40k',['render_sequence.py','--checkpoint',str(ROOT/'runs/formal_continue_40k/full_040000.pt'),'--output',str(ROOT/'sequences/40k_native')])
    source=ROOT/'sequences/40k_native';package=ROOT/'sequence_40k_display.zip';assert not package.exists()
    with zipfile.ZipFile(package,'w',zipfile.ZIP_STORED) as z:
        for p in sorted(source.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(source))
    state('GPU_RENDERING_AND_PACKAGING_COMPLETE_KEEP_ON',next_action='CPU visual review, report, local weights and Git delivery')
except BaseException as e:
    state('FAILED_POSTPROCESS',error=str(e),traceback=traceback.format_exc());raise
