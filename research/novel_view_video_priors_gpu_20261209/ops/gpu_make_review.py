"""CPU-only publication of key40 paired views; original PNGs and tensors stay remote."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
OFFSETS = [-1, 1, -2, 2]
KEY_RAWS = [104, 119, 134, 143]
TARGET_UUID = 'NTjq-OhZ_97OMJ4xwJAxXg'
NATIVE_WH = (832, 480)
COMMON_WH = (832, 468)
HEADER_H = 36
PAIR_WH = (COMMON_WH[0] * 2, COMMON_WH[1] + HEADER_H)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def font():
    candidates = ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                  '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf']
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, 19)
    return ImageFont.load_default()


def load_common(path):
    with Image.open(path) as image:
        assert image.size == NATIVE_WH, (str(path), image.size)
        return image.convert('RGB').crop((0, 6, 832, 474))


def pair_image(baseline, refined, case, raw, draw_font, envelope=None):
    pair = Image.new('RGB', PAIR_WH, '#0a111c')
    pair.paste(baseline, (0, HEADER_H))
    pair.paste(refined, (COMMON_WH[0], HEADER_H))
    draw = ImageDraw.Draw(pair)
    displacement = int(case.removeprefix('right'))
    suffix = f'right {displacement:+d} m / raw{raw:03d}'
    draw.text((14, 6), f'OmniRe 40K / {suffix}', font=draw_font, fill='#e6eef6')
    draw.text((846, 6), f'ReCamDriving / {suffix}', font=draw_font, fill='#8cddc0')
    draw.line((831, HEADER_H, 831, PAIR_WH[1] - 1), fill='#35495b', width=1)
    if envelope is not None:
        x0, y0, x1, y1 = envelope['canvas_bbox']
        x0, x1 = max(0., x0), min(831., x1)
        y0, y1 = max(0., y0 - 6), min(467., y1 - 6)
        if x1 > x0 and y1 > y0:
            for start_x in [0, 832]:
                box = (round(start_x + x0), round(HEADER_H + y0),
                       round(start_x + x1), round(HEADER_H + y1))
                draw.rectangle(box, outline='#8cddc0', width=2)
                label = '3D annotation envelope / vehicle 3'
                anchor_y = max(HEADER_H + 2, box[1] - 24)
                text_width = draw.textbbox((0, 0), label, font=draw_font)[2]
                anchor_x = max(start_x + 5, min(box[0] + 3, start_x + 826 - text_width))
                draw.text((anchor_x, anchor_y), label, font=draw_font,
                          fill='#8cddc0', stroke_width=2, stroke_fill='#0a111c')
    return pair


def encode_video(ffmpeg, path, frame_factory):
    command = [ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
               '-video_size', f'{PAIR_WH[0]}x{PAIR_WH[1]}', '-framerate', '10', '-i', '-',
               '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12', '-pix_fmt', 'yuv420p',
               '-threads', '4', '-movflags', '+faststart', str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
    try:
        for image in frame_factory():
            process.stdin.write(image.tobytes())
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        code = process.wait()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    assert code == 0, error
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt='rgb24')
    metadata = next(reader)
    count = 0
    for frame in reader:
        assert len(frame) == PAIR_WH[0] * PAIR_WH[1] * 3
        count += 1
    assert tuple(metadata['size']) == PAIR_WH and abs(metadata['fps'] - 10) < .01
    assert count == 40, count
    return dict(frames=count, fps=10, canvas_wh=list(PAIR_WH), crf=12,
                duration_s=count / 10., decode_passed=True)


def main(args):
    root = Path(args.root).resolve()
    output = Path(args.output).resolve() if args.output else root / 'reports/gpu_review'
    assert output.is_relative_to(root / 'reports'), 'Keep selected results under this task reports directory'
    for offset in OFFSETS:
        case = f'right{offset:+d}'
        complete_path = root / 'runs' / args.formal_template.format(case=case, offset=offset) / 'complete.json'
        assert complete_path.is_file(), f'Formal result is not complete: {complete_path}'
    gate_path = root / 'checks/gpu_smoke_passed.json'
    gate = json.loads(gate_path.read_text())
    assert gate['status'] == 'PASSED' and gate['real_gpu_seconds'] >= 600
    output.mkdir(parents=True, exist_ok=False)
    annotations = json.loads((root / 'prepared/target_track_projections.json').read_text())
    tracks = {(row['raw'], row['case']): row for row in annotations}
    draw_font = font()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    summaries = []
    expected_inputs = []
    for offset in OFFSETS:
        case = f'right{offset:+d}'
        slug = f'right_{"p" if offset > 0 else "m"}{abs(offset)}'
        formal = root / 'runs' / args.formal_template.format(case=case, offset=offset)
        complete = json.loads((formal / 'complete.json').read_text())
        assert complete['status'] == 'KEYCLIP_GENERATED' and complete['stage'] == 'formal'
        assert complete['case'] == case and complete['offset_right_m'] == offset
        assert complete['steps'] == 50 and complete['seed'] == 0
        assert complete['context_frames'] == 121 and complete['keyframes'] == 40
        assert complete['finite_model_outputs'] == 50
        assert len(complete['all_frame_rgb_sha256']) == 121
        baseline_dir = root / 'prepared/conditions/recam' / case / 'frames'
        condition = root / 'prepared/conditions/recam' / case / 'context.mp4'
        assert sha(condition) == complete['condition_sha256']
        destination = output / 'cases' / slug
        destination.mkdir(parents=True)
        keyframes = []
        for raw in range(104, 144):
            source = formal / 'keyframes' / f'{raw:03d}.png'
            assert sha(source) == complete['keyframe_sha256'][source.name]
            track = tracks[(raw, case)]
            assert track['target_track_uuid'] == TARGET_UUID and track['target_dataset_instance'] == 3
            assert track['evaluate']
            expected_inputs.append(dict(raw=raw, case=case, refined_png_sha256=sha(source),
                                        baseline_png_sha256=sha(baseline_dir / source.name)))
            if raw not in KEY_RAWS:
                continue
            baseline = load_common(baseline_dir / source.name)
            refined = load_common(source)
            paths = {}
            for kind, envelope in [('clean', None), ('envelope', track['expected_projection'])]:
                path = destination / f'{raw:03d}_{kind}.jpg'
                pair_image(baseline, refined, case, raw, draw_font, envelope).save(
                    path, quality=95, subsampling=0)
                paths[kind] = path.relative_to(output).as_posix()
            keyframes.append(dict(raw=raw, images=paths,
                                  annotation_projection=track['expected_projection']))
        video = destination / 'paired_key40_10hz.mp4'
        def frames():
            for raw in range(104, 144):
                name = f'{raw:03d}.png'
                yield pair_image(load_common(baseline_dir / name),
                                 load_common(formal / 'keyframes' / name), case, raw, draw_font)
        video_info = encode_video(ffmpeg, video, frames)
        summaries.append(dict(case=case, offset_right_m=offset, slug=slug,
                              label_zh=('右移' if offset > 0 else '左移') + f'{abs(offset)}m',
                              formal_run=formal.name, generation_status=complete['status'],
                              keyframes=keyframes, video=video.relative_to(output).as_posix(),
                              video_info=video_info, model_sha256=complete['model_sha256'],
                              source_sha256=complete['source_sha256'], condition_sha256=complete['condition_sha256'],
                              steps=50, seed=0, context_frames=121, evaluation_frames=40,
                              finite_model_outputs=complete['finite_model_outputs'],
                              peak_reserved_bytes=complete['peak_reserved_bytes'],
                              real_gpu_seconds=complete['real_gpu_seconds'],
                              pipeline_elapsed_seconds=complete['elapsed_seconds'],
                              gpu_name=complete['gpu_name'], gpu_uuid=complete['gpu_uuid'],
                              runner_sha256=complete['runner_sha256'],
                              route_contract_sha256=complete['route_contract_sha256'],
                              all_generated_frame_rgb_sha_count=len(complete['all_frame_rgb_sha256']),
                              attention_backend=json.loads((formal / 'attention_backend.json').read_text())))
        print('REVIEW_CASE_COMPLETE', case, flush=True)
    index = dict(status='FORMAL_KEY40_MEDIA_VERIFIED_SCIENTIFIC_REVIEW_PENDING',
                 scene='scene-065', generated_method='ReCamDriving', baseline='OmniRe-noSMPL 40K',
                 evaluation_raw=[104, 143], evaluation_frames_per_case=40, total_evaluation_frames=160,
                 source_context_raw=[64, 184], source_context_frames=121,
                 native_canvas_wh=list(NATIVE_WH), common_canvas_wh=list(COMMON_WH),
                 native_to_common_crop_xywh=[0, 6, 832, 468], fps=10, cases=summaries,
                 target_dataset_instance=3, target_uuid=TARGET_UUID,
                 time_contract=dict(vehicle_sampling='native raw/198',
                                    camera_pose='physical exposure pose',
                                    exposure_interpolation_enabled=False),
                 smoke=dict(status=gate['status'], real_gpu_seconds=gate['real_gpu_seconds'],
                            cold_replay_passed=gate['cold_replay_passed'],
                            next_case_entry_passed=gate['next_case_entry_passed'],
                            engineering_cases=gate['engineering_cases']),
                 assessment=dict(status='PENDING_VISUAL_REVIEW', human_verdict=None,
                                 identity=None, shape=None, geometry=None, road_markings=None,
                                 route_recommendation=None),
                 envelope_semantics='独立三维标注的投影包络；不作为精确像素轮廓真值',
                 neural_quality_metrics=None, raw_pngs_latents_and_weights_exported=False,
                 paired_video_encoding=dict(codec='libx264', crf=12, fps=10, pixel_format='yuv420p'))
    write(output / 'review_index.json', index)
    write(output / 'input_pixel_provenance.json', expected_inputs)
    manifest = [dict(path=p.relative_to(output).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
                for p in sorted(output.rglob('*')) if p.is_file()]
    write(output / 'manifest.json', dict(status='SELECTED_MEDIA_SHA_VERIFIED', files=manifest,
                                       total_bytes=sum(x['bytes'] for x in manifest),
                                       files_count=len(manifest), excludes_manifest_itself=True,
                                       model_weights_or_raw_arrays=False))
    print(json.dumps(dict(status=index['status'], output=str(output), cases=4,
                          videos=4, paired_jpg=32, evaluation_frames=160,
                          selected_bytes=sum(x['bytes'] for x in manifest))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--output')
    parser.add_argument('--formal-template', default='formal_{case}')
    main(parser.parse_args())
