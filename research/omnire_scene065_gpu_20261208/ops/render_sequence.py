"""Native unedited sequence at physical log cameras and a fixed +1m offset."""
from pathlib import Path
import argparse,copy,json,sys,subprocess,shutil
import numpy as np
import torch
from omegaconf import OmegaConf
from gpu_engine import ROOT,construct,write
from render_queries import inputs,png

@torch.no_grad()
def main(a):
    source=Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/prepared/views.json')
    views=json.loads(source.read_text());views=views.get('views',views) if isinstance(views,dict) else views
    front={v['raw']:v for v in views if v['camera']=='CAM_FRONT'};assert len(front)==199
    packets=json.loads((ROOT/'query_packets.json').read_text());world_to_omni=np.array(packets['source_world_to_omnire'])
    query={(p['raw'],p['case']):p['cameras'][0] for p in packets['packets']}
    rows=[]
    for raw in range(199):
        v=front[raw];original=np.array(v['T_source_world_from_camera']);E=np.array(v['T_world_from_ego_exposure'])
        for case,lat in [('yaw+0',0.),('lat+1',1.)]:
            T=original.copy();T[:3,3]+=lat*E[:3,1]
            spec=dict(camera='CAM_FRONT',K=v['K'],width=v['W'],height=v['H'],T_omnire_from_camera=(world_to_omni@T).tolist(),
                image_index=raw*3,native_frame_normed_time=raw/198.,exposure_normed_time=(v['model_timestamp']+1.98)/3.96)
            if (raw,case) in query:
                saved=query[raw,case]
                assert np.max(abs(np.array(spec['T_omnire_from_camera'])-np.array(saved['T_omnire_from_camera'])))<1e-8
                assert np.max(abs(np.array(spec['K'])-np.array(saved['K'])))<1e-8
            rows.append(dict(raw=raw,case=case,spec=spec))
    if a.audit_only:
        write(ROOT/'sequence_cpu_audit.json',dict(views=len(rows),frames=199,fixed_lateral_m=1.,query_roundtrip_verified=True,camera_refinement=False,edits=False));return
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    state=torch.load(a.checkpoint,map_location='cpu');trainer,dataset,roster=construct(OmegaConf.create(state['config']),state);trainer.set_eval();trainer.render_each_class=False
    replay=[]
    for row in rows:
        im,cam=inputs(row['spec'],row['raw'],'native');result=trainer(im,cam,novel_view=True)
        dest=root/row['case']/f'{row["raw"]:03}.png';dest.parent.mkdir(exist_ok=True);png(dest,result['rgb'])
        prior=ROOT/'renders/40k_native'/str(row['raw'])/row['case']/'CAM_FRONT/rgb.png'
        if prior.exists():
            from PIL import Image
            error=np.abs(np.asarray(Image.open(prior),dtype=np.int16)-np.asarray(Image.open(dest),dtype=np.int16))
            assert error.max()<=1,'sequence and same-state query mismatch'
            replay.append(dict(raw=row['raw'],case=row['case'],max_gray=int(error.max()),mae_gray=float(error.mean())))
        if row['raw']%25==0:print(json.dumps(dict(raw=row['raw'],case=row['case'])),flush=True)
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for case in ['yaw+0','lat+1']:
        subprocess.run([ffmpeg,'-v','error','-framerate','10','-i',str(root/case/'%03d.png'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(root/(case+'.mp4'))],check=True)
    write(root/'sequence_complete.json',dict(status='NATIVE_UNEDITED_SEQUENCE_COMPLETE',frames_per_path=199,gpu_renders=398,
        paths=['yaw+0','lat+1'],fps=10,checkpoint=a.checkpoint,replay=replay,source=str(source),diffusion=False,
        role='open camera path visualization with original recorded actor times; not a policy closed-loop experiment'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint');p.add_argument('--output');p.add_argument('--audit-only',action='store_true');main(p.parse_args())
