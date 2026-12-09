"""GPU entry prepared on CPU: frozen OmniRe queries at ReCamDriving's native canvas."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import subprocess

ROOT = Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
OMNI = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
CHECKPOINT = OMNI/'runs/formal_resume_25k_to_40k_20261208/full_040000.pt'
EXPECTED = 'a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911'


def main(args):
    queries = json.loads((ROOT/'prepared/target_queries.json').read_text())['queries']
    cases = args.cases.split(',')
    selected = [row for row in queries if row['case'] in cases]
    assert len(selected) == 121*len(cases)
    if args.validate_only:
        assert CHECKPOINT.is_file()
        print(json.dumps(dict(status='CPU_ENTRY_VALIDATED_GPU_NOT_RUN',queries=len(selected),checkpoint=str(CHECKPOINT))))
        return
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    assert torch.cuda.is_available(), 'GPU must be enabled before rendering'
    sys.path.insert(0,str(OMNI/'ops'))
    from gpu_engine import construct
    from render_queries import inputs, png
    h=hashlib.sha256()
    with CHECKPOINT.open('rb') as f:
        for b in iter(lambda:f.read(8*1048576),b''):h.update(b)
    assert h.hexdigest()==EXPECTED
    output=ROOT/'prepared/conditions/recam'
    assert not output.exists(), 'Preserve previous outputs; choose a separate replay directory'
    state=torch.load(str(CHECKPOINT),map_location='cpu')
    trainer,dataset,roster=construct(OmegaConf.create(state['config']),state)
    trainer.set_eval();trainer.render_each_class=False
    with torch.inference_mode():
        for row in selected:
            folder=output/row['case']/'frames';folder.mkdir(parents=True,exist_ok=True)
            image,camera=inputs(row,row['raw'],'native')
            result=trainer(image,camera,novel_view=True)
            png(folder/f'{row["raw"]:03}.png',result['rgb'])
            if row['raw'] in [104,119,134,143]:
                print(json.dumps(dict(case=row['case'],raw=row['raw'],key=True)),flush=True)
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for case in cases:
        folder=output/case
        for label,start,length in [('context',64,121),('key40',104,40)]:
            subprocess.run([ffmpeg,'-v','error','-framerate','10','-start_number',str(start),'-i',str(folder/'frames/%03d.png'),
                            '-frames:v',str(length),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(folder/(label+'.mp4'))],check=True)
    proof=dict(status='NATIVE_CONDITIONS_RENDERED',queries=len(selected),checkpoint_sha256=EXPECTED,
               camera_refinement=False,scene_training_updates=0,diffusion=False)
    (output/'render_complete.json').write_text(json.dumps(proof,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cases',default='right-1,right+1,right-2,right+2')
    p.add_argument('--validate-only',action='store_true')
    main(p.parse_args())
