"""Collect existing images and score raw039 full-pose renders against one RGB observation."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT/'deliverables/research'
RESULT = RESEARCH/'S1_raw039_rgb_20261210'
ART = Path('D:/worldsim_artifacts')
MEDIA = ART/'S1_raw039_rgb_20261210/media'
GT = RESEARCH/'S1_multiview_A9_20261204/evidence_P0/data/images/039_CAM_FRONT_LEFT.png'
CAM = '039_CAM_FRONT_LEFT.png'
DIAG = ART/'S1_front3_20k_20261209/diagnosis'
AREAS = {'full':(0,0,480,320),'central':(140,90,278,183),'sky':(25,0,125,40),'road':(150,205,300,245)}
SOURCES = {
    'observed':GT,
    'single10':RESEARCH/'S1_novel_view_diagnosis_20261207/results/s1/039_yaw+0_CAM_FRONT_LEFT.png',
    'three5':ART/'S1_front3_10k_20261209/review/step_005000'/CAM,
    'three10':ART/'S1_front3_10k_20261209/review/step_010000'/CAM,
    'screen5':ART/'S1_front3_hugsim_screen_20261210/review/step_005000'/CAM,
    'screen10':ART/'S1_front3_hugsim_screen_20261210/review/step_010000'/CAM,
    'hugsim':RESEARCH/'S1_novel_view_diagnosis_20261207/results/hugsim/039_yaw+0_CAM_FRONT_LEFT.png',
    'omni5':RESEARCH/'OmniRe_scene065_gpu_20261208/results/5k/39/yaw+0/CAM_FRONT_LEFT/rgb.png',
    'omni40':RESEARCH/'OmniRe_lateral_40k_20261209/images/40k/039_yaw+0_CAM_FRONT_LEFT.png'
}


def read_image(p):
    with Image.open(p) as img:
        return np.array(img.convert('RGB'))


def main():
    read = lambda path: json.loads(path.read_bytes())
    sha = lambda data: hashlib.sha256(data).hexdigest()
    rgb = read(RESULT/'rgb_support.json')
    probe = read(RESULT/'checkpoint_probe.json')
    gt = read_image(GT)
    assert sha(GT.read_bytes()) == rgb['supervision']['target_sha']
    MEDIA.mkdir(exist_ok=True,parents=True)
    rows = {}
    for name,p in SOURCES.items():
        a=read_image(p)
        assert a.shape==(320,480,3)
        src_hash=sha(p.read_bytes())
        dst=MEDIA/(name+'.png')
        shutil.copyfile(p,dst)
        assert src_hash==sha(dst.read_bytes())
        entry=dict(source=str(p), sha256=src_hash, pixel_sha256=sha(a.tobytes()), regions={})
        if name!='observed':
            for region,(x0,y0,x1,y1) in AREAS.items():
                err=a[y0:y1,x0:x1].astype('float64')-gt[y0:y1,x0:x1]
                entry['regions'][region]=dict(mae=float(abs(err).mean()), psnr_db=float(10*np.log10(255**2/(err**2).mean())))
        rows[name]=entry
    attachments={'three10':'codex-clipboard-9dd2f5a2-ccfc-4b03-acb5-5defb784de39.png',
                 'single10':'codex-clipboard-466bb6be-4c09-4499-9881-214132a66523.png'}
    temp=Path('C:/Users/DENGYU~1/AppData/Local/Temp')
    for model, name in attachments.items():
        assert sha(read_image(temp/name).tobytes())==rows[model]['pixel_sha256']
    sheet_path=DIAG/'step_010000/039_CAM_FRONT_LEFT/suppression.png'
    sheet=read_image(sheet_path)
    assert sheet.shape==(1376,1440,3)
    # Native panel draws a one-pixel outline on each otherwise full-resolution frame.
    clean=np.ones((320,480),bool)
    clean[[90,182],140:278]=False
    clean[90:183,[140,277]]=False
    assert np.array_equal(sheet[24:344,:480][clean],read_image(SOURCES['three10'])[clean])
    assert np.array_equal(sheet[24:344,480:960][clean],gt[clean])
    Image.fromarray(sheet[712:1032,:480]).save(MEDIA/'near_off.png')
    native={}
    for step in (5000,10000):
        ev=read(DIAG/f'step_{step:06}/039_CAM_FRONT_LEFT/evidence.json')
        central=ev['regions']['central']
        variant=ev['suppression']['static_nearer_than_5m']
        native[f'three{step//1000}']=dict(central_mae=central['base_rgb_mae_gray'],depth_p50=central['rendered_depth_m']['median'],
            near_mass=variant['central_visible_mass_removed'], muted_near_mae=variant['regions']['central']['mae_to_gt_gray'],
            actor_mass=central['visible_actor_mass'], measured_count=central['sparse_static_lidar_pixels'],
            lidar_p50=central['sparse_static_lidar_depth_m']['median'],top32_lineages=sorted({a['lineage'] for a in ev['top_32']}),
            shadow_only_rgb_change=ev['suppression']['disable_shadow_only']['central_rgb_change_mae_gray'])
        fc=read(RESEARCH/'S1_front3_hugsim_screen_20261210'/f'step_{step:06}/metrics.json')
        sg=fc['proofs']['geometry']['data']['screened']['regions']['central']
        native[f'screen{step//1000}']=dict(central_mae=sg['base_rgb_mae_gray'],depth_p50=sg['rendered_depth_m']['median'],
            near_mass=sg['static_nearer_than_5m_alpha_t'])
    comparison=read(RESEARCH/'S1_front3_seed_coverage_20261210/paired_rgb.json')['10000']
    near=probe['models']['three_camera']['near']
    replay_error=abs(near['roi_mean_visible_near_static_alpha']-native['three10']['near_mass'])
    assert replay_error<.00001 and near['largest_32_row_lineages']==[189707]*32
    assert abs(rows['three10']['regions']['central']['mae']-native['three10']['central_mae'])<.1
    result=dict(images=rows,regions_xyxy_exclusive=AREAS,screenshot_native_matches=attachments,native_roi=native,
        native_near_off_display=dict(source=str(sheet_path),source_sha256=sha(sheet_path.read_bytes()),
                                     panel_index_zero_based=6,full_native_frame=[480,320],overlay='one-pixel native ROI outline'),
        full_mask_note='Full uses all 480x320 displayed pixels, independent of held-out valid-PSNR masks.',
        groups_valid_psnr=comparison['groups'],raw039_valid_psnr=next(r for r in comparison['rows'] if r['raw']==39 and r['camera']=='CAM_FRONT_LEFT'),
        native_cpu_near_mass_abs_error=replay_error)
    (RESULT/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for k,v in rows.items():
        if k!='observed':
            print(k, {r:round(m['mae'],3) for r,m in v['regions'].items()})
    print('native',native)


if __name__=='__main__':
    main()
