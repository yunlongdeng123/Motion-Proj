"""Prepare measured RGB, fixed camera queries and independently projected track boxes."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
OMNI = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
DATA = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208/data/processed/validation/065')
VIEWS = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/prepared/views.json')
WIDTH, HEIGHT = 832, 480
OFFSETS = [-2., -1., 1., 2.]
CONTEXT = (64, 184)
KEYFRAMES = (104, 143)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def inputs():
    views = json.loads(VIEWS.read_text())
    views = views.get('views', views) if isinstance(views, dict) else views
    front = {v['raw']: v for v in views if v['camera'] == 'CAM_FRONT'}
    assert sorted(front) == list(range(199))
    instances = json.loads((DATA/'instances/instances_info.json').read_text())
    return front, instances


def transform(raw, front):
    view = front[raw]
    image = Image.open(DATA/'images'/f'{raw:03}_0.jpg')
    w, h = image.size
    sx, sy = w/view['W'], h/view['H']
    k = np.array(view['K'])
    k = np.diag([sx, sy, 1.]) @ k
    scale = max(WIDTH/w, HEIGHT/h)
    rw, rh = round(w*scale), round(h*scale)
    top, left = round((rh-HEIGHT)/2.), round((rw-WIDTH)/2.)
    # PIL resize maps pixel centers; keep its half-pixel offset in calibration.
    a = np.array([[rw/w, 0., (rw/w-1)/2.-left],
                  [0., rh/h, (rh/h-1)/2.-top], [0., 0., 1.]])
    raw_calibration = np.loadtxt(DATA/'intrinsics/0.txt').reshape(-1)
    raw_k = np.array([[raw_calibration[0], 0., raw_calibration[2]],
                      [0., raw_calibration[1], raw_calibration[3]], [0., 0., 1.]])
    return dict(native_size=[w, h], resized_size=[rw, rh], crop_top=top, crop_left=left,
                raw_K=raw_k, rectified_K=k, distortion=raw_calibration[4:9],
                preprocessing_affine=a, K=a@k)


def clean_frame(raw, front):
    p = transform(raw, front)
    image = np.array(Image.open(DATA/'images'/f'{raw:03}_0.jpg').convert('RGB'))
    w, h = p['native_size']
    maps = cv2.initUndistortRectifyMap(p['raw_K'], p['distortion'], None, p['rectified_K'],
                                     (w, h), cv2.CV_32FC1)
    rectified = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    image = Image.fromarray(rectified).resize(tuple(p['resized_size']), Image.Resampling.BILINEAR)
    x, y = p['crop_left'], p['crop_top']
    return image.crop((x, y, x+WIDTH, y+HEIGHT)), p


def box_at(instance, raw):
    annotation = instance['frame_annotations']
    if raw not in annotation['frame_idx']:
        return None
    index = annotation['frame_idx'].index(raw)
    pose = np.array(annotation['obj_to_world'][index])
    size = np.array(annotation['box_size'][index])
    corners = np.array([[x, y, z] for x in [-.5, .5] for y in [-.5, .5] for z in [-.5, .5]]) * size
    return corners @ pose[:3, :3].T + pose[:3, 3]


def project(corners, camera, k):
    points = (corners-camera[:3, 3]) @ camera[:3, :3]
    if np.min(points[:, 2]) <= .1:
        return None
    uv = points @ k.T
    uv = uv[:, :2] / uv[:, 2:]
    box = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]
    visible = [max(0., box[0]), max(0., box[1]), min(WIDTH-1., box[2]), min(HEIGHT-1., box[3])]
    if visible[2] <= visible[0] or visible[3] <= visible[1]:
        return None
    return dict(amodal_bbox=box, canvas_bbox=visible, optical_depth_m=float(np.mean(points[:, 2])),
                canvas_fraction=(visible[2]-visible[0])*(visible[3]-visible[1]) / ((box[2]-box[0])*(box[3]-box[1])))


def catalog():
    front, instances = inputs()
    preview = ROOT/'reports/input_previews'
    preview.mkdir(parents=True, exist_ok=True)
    result = []
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    for raw in [39, 119, 194]:
        image, p = clean_frame(raw, front)
        image.save(preview/f'{raw:03}_clean.png')
        draw = ImageDraw.Draw(image)
        camera = np.array(front[raw]['T_source_world_from_camera'])
        for key, instance in instances.items():
            if instance['class_name'] != 'Vehicle':
                continue
            corners = box_at(instance, raw)
            row = project(corners, camera, p['K']) if corners is not None else None
            if row:
                draw.rectangle(row['canvas_bbox'], outline='#73e2bd', width=2)
                draw.text(tuple(row['canvas_bbox'][:2]), key, fill='#ffe68a', font=font, stroke_width=1, stroke_fill='#17222e')
                result.append(dict(raw=raw, dataset_instance=int(key), track_uuid=instance['id'], **row))
        image.save(preview/f'{raw:03}_track_catalog.png')
    write(ROOT/'checks/track_catalog.json', result)
    print('CATALOG',json.dumps([r for r in result if r['raw']==119 and r['optical_depth_m']<35]),flush=True)


def main(target_id):
    front, instances = inputs()
    assert str(target_id) in instances
    images = ROOT/'prepared/source_frames'
    images.mkdir(parents=True, exist_ok=False)
    old = json.loads((OMNI/'query_packets.json').read_text())
    old_queries = {(p['raw'], p['case']): p['cameras'][0] for p in old['packets']}
    world_to_omni = np.array(old['source_world_to_omnire'])
    windows = [dict(id='w064_184', start=64, end=184)]
    frames, queries, tracks = [], [], []
    sign_residual, prior_pose_error = 0., 0.
    for raw in range(CONTEXT[0], CONTEXT[1]+1):
        image, preprocessing = clean_frame(raw, front)
        path = images/f'{raw:03}.png'
        image.save(path, compress_level=3)
        view = front[raw]
        k = preprocessing['K']
        base = np.array(view['T_source_world_from_camera'])
        ego = np.array(view['T_world_from_ego_exposure'])
        frames.append(dict(raw=raw, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           timestamp_s=view['timestamp_s'], frame_timestamp_us=view['frame_timestamp_us'],
                           exposure_offset_ms=view['exposure_offset_ms'], K=k.tolist()))
        for right in OFFSETS:
            legacy_offset = -right
            camera = base.copy()
            camera[:3, 3] += legacy_offset*ego[:3, 1]
            displacement_in_camera = base[:3, :3].T @ (camera[:3, 3]-base[:3, 3])
            residual = float(np.linalg.norm(displacement_in_camera-np.array([right, 0., 0.])))
            sign_residual = max(sign_residual, residual)
            legacy_case = f'lat{legacy_offset:+g}'
            camera_omni = world_to_omni@camera
            if (raw, legacy_case) in old_queries:
                prior_pose_error = max(prior_pose_error, float(abs(camera_omni-np.array(old_queries[raw, legacy_case]['T_omnire_from_camera'])).max()))
            row = dict(raw=raw, case=f'right{right:+g}', lateral_offset_m=right, legacy_case=legacy_case,
                       timestamp_s=view['timestamp_s'], K=k.tolist(), width=WIDTH, height=HEIGHT,
                       T_source_world_from_camera=camera.tolist(), T_omnire_from_camera=camera_omni.tolist(),
                       image_index=raw*3, native_frame_normed_time=raw/198., exposure_normed_time=(view['model_timestamp']+1.98)/3.96,
                       camera='CAM_FRONT', scalar_pose_residual_m=residual,
                       evaluate=KEYFRAMES[0] <= raw <= KEYFRAMES[1])
            queries.append(row)
            corners = box_at(instances[str(target_id)], raw)
            projected = project(corners, camera, k) if corners is not None else None
            tracks.append(dict(raw=raw, case=row['case'], target_dataset_instance=target_id,
                               target_track_uuid=instances[str(target_id)]['id'], expected_projection=projected,
                               evaluate=row['evaluate'],
                               role='independent Waymo 3D annotation; projected envelope, not pixel silhouette truth'))
        if raw%25 == 0:
            print('SOURCE_FRAME',raw,flush=True)
    assert len(queries)==484 and sum(r['evaluate'] for r in queries)==160
    assert prior_pose_error<1e-8 and sign_residual<.01
    covered = set(i for window in windows for i in range(window['start'],window['end']+1))
    assert set(range(KEYFRAMES[0],KEYFRAMES[1]+1)).issubset(covered)
    write(ROOT/'prepared/source_frames.json',frames)
    write(ROOT/'prepared/target_queries.json',dict(queries=queries,world_to_omnire=world_to_omni.tolist()))
    write(ROOT/'prepared/target_track_projections.json',tracks)
    ffmpeg = subprocess.check_output([str(OMNI/'env/bin/python'),'-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True).strip()
    videos = ROOT/'prepared/source_videos'
    videos.mkdir(exist_ok=True)
    for name, start, length in [('key104_143',104,40)]+[(w['id'],w['start'],121) for w in windows]:
        subprocess.run([ffmpeg,'-v','error','-framerate','10','-start_number',str(start),'-i',str(images/'%03d.png'),
                        '-frames:v',str(length),'-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-movflags','+faststart',str(videos/(name+'.mp4'))],check=True)
    result=dict(status='CPU_SOURCE_AND_QUERY_PREPARED',frames=121,evaluation_frames=40,evaluation_range=list(KEYFRAMES),
                source_fps=10.,output_canvas=[WIDTH,HEIGHT],queries=484,evaluation_queries=160,
                target_dataset_instance=target_id,target_track_uuid=instances[str(target_id)]['id'],
                windows=windows,street_windows=[dict(start=104,end=128),dict(start=119,end=143)],
                prg_window=dict(start=78,end=170),
                neural_context_frames=121,clip_carryover='no ReCamDriving concatenation; evaluate only key40',
                native_default_export_fps=24,evaluation_export_fps=10,
                prior_physical_pose_max_error=prior_pose_error,legacy_to_recam_sign='recam right_m = -legacy lat_m',
                scalar_pose_residual_max_m=sign_residual,
                preprocessing={key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in transform(0,front).items()},
                condition_render_status='PENDING_GPU_NATIVE_832x480',gpu_forwards=0,scene_training_updates=0)
    write(ROOT/'checks/scene_cpu_ready.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--catalog',action='store_true')
    parser.add_argument('--target-id',type=int)
    args=parser.parse_args()
    catalog() if args.catalog else main(args.target_id)
