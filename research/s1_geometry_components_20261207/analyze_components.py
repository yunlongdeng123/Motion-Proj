"""独立CPU归约、米制协方差诊断及离线图像。"""
from pathlib import Path
import json
import hashlib
import shutil
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

HERE = Path(os.environ.get('S1_COMPONENT_REPORT', Path(__file__).resolve().parents[1]))
WORK = HERE.parents[2]
RAW = Path(os.environ.get('S1_COMPONENT_RAW', WORK / '_remote/S1_geometry_components_20261207/raw'))
PREV = Path(os.environ.get('S1_COMPONENT_PREV', WORK / '_remote/S1_novel_view_diagnosis_20261207/raw'))
REC = Path(os.environ.get('S1_COMPONENT_RECOVERY', 'D:/worldsim_artifacts/S1_full_scene_retrain_20261206/recovery'))
MODELS = ['s1', 'added5k']
RAWS = [119, 194]
CASES = ['lat-1', 'yaw+0', 'lat+1']
FONT = 'C:/Windows/Fonts/msyh.ttc'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def quant(v):
    v = np.asarray(v, dtype=float)
    return dict(n=len(v), p50=float(np.median(v)), p90=float(np.quantile(v, .9)),
                p95=float(np.quantile(v, .95)), p99=float(np.quantile(v, .99)), max=float(v.max())) if len(v) else dict(n=0)


def colorize(v, mask, lo, hi, cmap='turbo'):
    import matplotlib
    x = matplotlib.colormaps[cmap](np.clip((v-lo)/(hi-lo), 0, 1))[..., :3]
    x[~mask] = np.array([.045, .065, .095])
    return Image.fromarray(np.rint(x*255).astype('uint8'))


def contact(images, captions, dest, cols=3, width=480):
    h = 320
    out = Image.new('RGB', (cols*width, ((len(images)+cols-1)//cols)*(h+44)), '#101b29')
    d = ImageDraw.Draw(out)
    font = ImageFont.truetype(FONT, 17)
    for j, (im, caption) in enumerate(zip(images, captions)):
        x, y = j%cols*width, j//cols*(h+44)
        if isinstance(im, (str, Path)):
            im = Image.open(im).convert('RGB')
        im.thumbnail((width, h))
        out.paste(im, (x, y+44))
        d.text((x+9, y+10), caption, font=font, fill='#d9e9f8')
    out.save(dest)


def actor_inventory():
    for model in MODELS:
        ims, caps = [], []
        metrics = read(RAW/model/'metrics.json')['rows']
        for raw in RAWS:
            poses = {r['actor']:r for r in read(RAW/model/f'actors_{raw:03}.json')}
            row = next(r for r in metrics if r['raw']==raw and r['case']=='yaw+0')
            for a in row['instances']:
                aid = a['actor']; b = a['bbox']
                im = Image.open(RAW/model/f'{raw:03}_yaw+0_actor{aid}_only.png').convert('RGB')
                b = [max(0,b[0]-8), max(0,b[1]-8), min(480,b[2]+8), min(320,b[3]+8)]
                crop = im.crop(b)
                crop.thumbnail((470,310))
                canvas = Image.new('RGB',(480,320),'#2e2e2e')
                canvas.paste(crop, ((480-crop.width)//2,(320-crop.height)//2))
                ims.append(canvas)
                z = poses[aid]['centre_camera_m'][2]
                caps.append(f'raw{raw} / actor{aid} / 前向距离 {z:.1f}m')
        contact(ims,caps,HERE/f'actor_inventory_{model}.jpg')


def depths():
    rows = []
    for model in MODELS:
        for raw in RAWS:
            ims, caps = [], []
            for kind, label in [('rgb','RGB'),('depth','光学深度 0–50m'),('std','射线深度标准差 0–3m'),('error','静态 LiDAR 残差 0–2m')]:
                for case in CASES:
                    z = np.load(PREV/model/f'{raw:03}_{case}_CAM_FRONT_fields.npz')
                    v = z['expected_depth_m']; a = z['alpha']
                    if kind=='rgb':
                        im = Image.open(PREV/model/f'{raw:03}_{case}_CAM_FRONT.png').convert('RGB')
                    elif kind=='depth':
                        im = colorize(v, a>.5, 0, 50)
                    elif kind=='std':
                        im = colorize(np.sqrt(np.maximum(z['depth_variance_m2'],0)),a>.5,0,3,'magma')
                    else:
                        measured = z['measured_static_depth_m']; mask = measured>0
                        im = colorize(abs(v-measured),mask,0,2,'magma')
                        # Sparse support is drawn as 2x2 marks for inspection;
                        # numerical reductions always use the original pixels.
                        im = im.filter(__import__('PIL.ImageFilter',fromlist=['MaxFilter']).MaxFilter(3))
                        err = abs(v-measured)
                        road = mask & (z['measured_road_depth_m']>0) & (abs(z['measured_road_depth_m']-measured)<.1)
                        rows.append(dict(model=model,raw=raw,case=case,static_error_m=quant(err[mask]),road_error_m=quant(err[road]),
                            depth_std_m=quant(np.sqrt(np.maximum(z['depth_variance_m2'][road],0)))))
                    ims.append(im);caps.append(f'{case} · {label}')
            contact(ims,caps,HERE/f'depth_{model}_{raw}.jpg')
    write(HERE/'depth_metrics.json',rows)


def geometry():
    supports = np.load(REC/'prepared/supports.npz')
    road = supports['road_candidate']
    packets = read(PREV/'packets.json')['packets']
    rows, visuals = [], {}
    rng = np.random.default_rng(20261207)
    for model in MODELS:
        for raw in RAWS:
            spec = next(p for p in packets if p['raw']==raw and p['case']=='yaw+0')['cameras'][0]
            T = np.array(spec['T_source_world_from_camera'])
            road_xyz = (supports['xyz_world'][road]-T[:3,3]) @ T[:3,:3]
            road_normal = supports['normal_world'][road] @ T[:3,:3]
            tree = cKDTree(road_xyz)
            for role in ['static','dynamic']:
                z = np.load(RAW/model/f'geometry_{raw:03}_{role}.npz')
                xyz,sigma,axes,opacity,owner = [z[k] for k in ['xyz_camera_m','sigma_m','axes_camera','opacity','owner']]
                largest = sigma.max(1); smallest = sigma.min(1); ratio=largest/np.maximum(smallest,1e-8)
                groups = [('all',np.ones(len(xyz),bool))]
                if role=='static':
                    dist,near = tree.query(xyz,workers=2)
                    groups.append(('measured_road_near03',dist<.3))
                    normal_in_axes=np.einsum('nij,ni->nj',axes,road_normal[near])
                    thickness=np.sqrt(np.sum((normal_in_axes*sigma)**2,1))
                else:
                    groups.extend((f'actor{a}',owner==a) for a in np.unique(owner))
                for name,mask in groups:
                    if not mask.any():continue
                    r=dict(model=model,raw=raw,role=role,group=name,n=int(mask.sum()),sigma_max_m=quant(largest[mask]),
                        sigma_min_m=quant(smallest[mask]),axis_ratio=quant(ratio[mask]),
                        sigma_max_over05_fraction=float(np.mean(largest[mask]>.5)),
                        sigma_max_over025_fraction=float(np.mean(largest[mask]>.25)),
                        axis_ratio_over10_fraction=float(np.mean(ratio[mask]>10)))
                    if name=='measured_road_near03':r.update(normal_sigma_m=quant(thickness[mask]),normal_sigma_over005_fraction=float(np.mean(thickness[mask]>.05)))
                    rows.append(r)
                    # Deterministic centers and actual 2-sigma axes. Large rows
                    # intentionally shown along with an ordinary random sample.
                    ids=np.flatnonzero(mask)
                    near_ids=ids[(xyz[ids,2]<45)&(abs(xyz[ids,0])<22)&(abs(xyz[ids,1])<10)]
                    if not len(near_ids):continue
                    center_ids=rng.choice(near_ids,min(len(near_ids),3500),replace=False)
                    big=near_ids[np.argsort(largest[near_ids])[-35:]]
                    thin=near_ids[np.argsort(ratio[near_ids])[-35:]]
                    ordinary=rng.choice(near_ids,min(len(near_ids),50),replace=False)
                    ell=np.unique(np.r_[big,thin,ordinary])
                    visual_name = ('static' if name=='all' else 'road') if role=='static' else ('dynamic' if name=='all' else name)
                    visuals[f'{model}_{raw}_{visual_name}']=dict(
                        centers=np.round(xyz[center_ids][:,[0,2,1]]*[1,1,-1],4).tolist(),
                        ellipsoid_centers=np.round(xyz[ell][:,[0,2,1]]*[1,1,-1],5).tolist(),
                        sigma_m=np.round(sigma[ell],6).tolist(),
                        axes=np.round(axes[ell][:,[0,2,1],:]*np.array([1,1,-1])[None,:,None],6).tolist(),
                        row_id=z['row_id'][ell].tolist(), opacity=np.round(opacity[ell],4).tolist(),
                        selection='35 largest + 35 highest axis ratio + 50 seeded samples; frustum active, not visibility weighted')
    write(HERE/'shape_metrics.json',rows)
    # Script payload works directly over file:// without fetch/CORS.
    (HERE/'geometry_data.js').write_text('window.GEOMETRY='+json.dumps(visuals,separators=(',',':'))+';',encoding='utf-8')


def main():
    HERE.mkdir(exist_ok=True)
    depths()
    if (RAW/'gpu_complete.json').exists():
        actor_inventory();geometry()
    print('CPU_ANALYZED')


if __name__=='__main__':main()
