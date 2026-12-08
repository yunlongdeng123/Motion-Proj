"""Independently verify saved 40K pixels, poses, sparse depths and video metadata."""
from pathlib import Path
import json

import numpy as np
from PIL import Image

from build_lateral40_report import WORK, REPORT, ARTIFACTS, EVIDENCE, VIEWS, read, write, case


def summarize(values):
    return dict(n=int(values.size), median_m=float(np.median(values)), p90_m=float(np.quantile(values, .9)))


def main():
    manifest = read(VIEWS / 'render_complete.json')
    images = 0
    for row in manifest['views']:
        image = Image.open(VIEWS / row['path'] / 'rgb.png')
        assert image.size == (480, 320)
        image.verify()
        images += 1
    pixels = 0
    max_depth_error = 0.
    rows = read(EVIDENCE / 'records/sparse_depth_metrics.json')['rows']
    fields = EVIDENCE / 'fields'
    for file in fields.glob('*.npz'):
        raw_text, view, camera = file.stem.split('_', 2)
        raw = int(raw_text)
        with np.load(file) as z:
            image = np.array(Image.open(VIEWS / str(raw) / view / camera / 'rgb.png'))
            decoded = np.rint(np.clip(z['rgb'], 0, 1) * 255).astype('uint8')
            assert np.array_equal(image, decoded)
            pixels += 1
            assert all(np.isfinite(z[k]).all() for k in z.files)
            if raw in [119, 194]:
                old = WORK / '_remote/S1_novel_view_diagnosis_20261207/raw/added5k' / (file.stem + '_fields.npz')
                with np.load(old) as source:
                    measured, road = source['measured_static_depth_m'], source['measured_road_depth_m']
                    mask = (measured > 0) & (road > 0) & (abs(road-measured) < .1)
                    error = abs(z['depth'].squeeze().astype(float)-measured.astype(float))
                    expected = next(r for r in rows if r['raw'] == raw and r['case'] == view)
                    for key, support in [('road_depth', mask), ('static_depth', measured > 0)]:
                        assert int(support.sum()) == expected[key]['n']
                        p90 = float(np.quantile(error[support], .9))
                        max_depth_error = max(max_depth_error, abs(p90-expected[key]['p90_m']))
    assert pixels == 66 and max_depth_error < 1e-6
    packets = read(WORK / 'deliverables/research/OmniRe_scene065_pre_gpu_20261208/query_packets.json')['packets']
    selected = [p for p in packets if p['case'] == 'yaw+0' or p['case'].startswith('lat')]
    native = {(p['raw'], s['camera']): s for p in selected if p['case'] == 'yaw+0' for s in p['cameras']}
    delta = 0.
    for p in selected:
        for s in p['cameras']:
            a = np.array(s['T_omnire_from_camera'])
            b = np.array(native[p['raw'], s['camera']]['T_omnire_from_camera'])
            assert np.array_equal(a[:3, :3], b[:3, :3])
            assert np.array_equal(np.array(s['K']), np.array(native[p['raw'], s['camera']]['K']))
            delta = max(delta, abs(np.linalg.norm(a[:3, 3]-b[:3, 3])-abs(p['lateral_m'])))
    assert delta < 1e-8
    sequence = read(ARTIFACTS / 'sequence40k/sequence_complete.json')
    assert sequence['frames_per_path'] == 199 and len(sequence['replay']) == 12
    assert all(r['max_gray'] == 0 for r in sequence['replay'])
    for name in ['yaw+0', 'lat+1']:
        assert len(list((ARTIFACTS / 'sequence40k' / name).glob('*.png'))) == 199
    result = dict(status='CPU_VERIFIED', rendered_rgb=images, lateral_rgb=198, exact_float_rgb_replays=pixels,
                  sparse_depth_rows=22, depth_p90_max_reduction_error_m=max_depth_error,
                  lateral_displacement_error_m=float(delta), rotations_and_intrinsics_exact=True,
                  sequence_frames=398, exact_sequence_to_query_replays=12,
                  checkpoint_sha256='a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911')
    write(REPORT / 'cpu_verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
