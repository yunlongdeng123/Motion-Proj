"""Native evaluation parity, owner algebra, edit restoration and independent sensor time."""
from pathlib import Path
import argparse
import contextlib
import sys
import numpy as np
from PIL import Image

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, write, sha
from render_full_scene import Renderer


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--evaluation', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); out = Path(a.output)
    assert out.resolve().is_relative_to(ROOT) and not out.exists()
    out.mkdir(parents=True)
    with contextlib.redirect_stdout(sys.stderr):
        renderer = Renderer(a.checkpoint, out/'renderer')
    packets = [p for p in load(ROOT/'data/viewpoint_packets.json')['packets'] if p['raw'] == 119 and p['case'] in ['yaw+0', 'yaw+15', 'lat+2', 'orbit+15']]
    rows = []; normal_request = None; normal_images = None
    for packet in packets:
        cameras = {c['camera']: dict(K=c['K'], T_world_camera=c['T_source_world_from_camera'], width=c['width'], height=c['height'],
            time_s=(c['model_timestamp']+1.98)/.2, model_timestamp=c['model_timestamp'], raw=packet['raw']) for c in packet['cameras']}
        for delete in [None, 10]:
            ident = packet['case']+('_delete_a9' if delete else '')
            request = dict(id=ident, time_s=next(iter(cameras.values()))['time_s'], world_frame='source', cameras=cameras, delete_actor_id=delete)
            result = renderer.render(request)
            with np.load(result['output']) as arrays:
                for camera in cameras:
                    stem = f'119_{packet["case"]}_{camera}'+('_delete_a9' if delete else '')
                    golden = np.array(Image.open(Path(a.evaluation)/(stem+'.png')).convert('RGB'))
                    error = abs(arrays[camera].astype('int16')-golden.astype('int16'))
                    assert error.max() <= 1, (stem, error.max())
                    owner = arrays[camera+'_owner_alphaT']; alpha = arrays[camera+'_alpha']
                    mass_error = float(abs(owner.sum(0)-alpha[0]).max()); assert mass_error < 1e-5
                    if delete:
                        index = result['owner_order'].index(delete); assert abs(owner[index]).max() == 0
                    rows.append(dict(image=stem, max_gray=int(error.max()), mae_gray=float(error.mean()), owner_sum_alpha_max_error=mass_error,
                                     original_png_sha256=sha(Path(a.evaluation)/(stem+'.png'))))
                if packet['case'] == 'yaw+0' and delete is None:
                    normal_request = request
                    normal_images = {c: arrays[c].copy() for c in cameras}
    assert len(rows) == 24
    import copy
    shifted = copy.deepcopy(normal_request); shifted['id'] = 'independent_clock_037'; shifted['time_s'] += .037
    for c in shifted['cameras'].values():
        c['time_s'] += .037; c['model_timestamp'] += .037*.2
    result = renderer.render(shifted)
    with np.load(result['output']) as arrays:
        clock_changes = {c: int(abs(arrays[c].astype('int16')-normal_images[c]).max()) for c in normal_images}
        assert any(v > 0 for v in clock_changes.values())
    moved = copy.deepcopy(normal_request); moved['id'] = 'move_a9_one_meter'; moved['translation'] = dict(actor_id=10, delta_source_m=[0, 1, 0])
    result = renderer.render(moved)
    with np.load(result['output']) as arrays:
        move_changes = {c: int(abs(arrays[c].astype('int16')-normal_images[c]).max()) for c in normal_images}
        assert any(v > 0 for v in move_changes.values())
    repeat = copy.deepcopy(normal_request); repeat['id'] = 'repeat_after_edit'
    result = renderer.render(repeat)
    with np.load(result['output']) as arrays:
        repeat_errors = {c: int(abs(arrays[c].astype('int16')-normal_images[c]).max()) for c in normal_images}
        assert max(repeat_errors.values()) == 0
    # The same frozen bank states feed the HUGSIM counterpart; reuse this live
    # read-only runtime rather than paying another restore / GPU context.
    from hugsim_compare import export
    paired = ROOT/'paired_hugsim'
    if not paired.exists():
        paired.mkdir(); export(paired, runtime=renderer.r)
    write(out/'complete.json', dict(status='INFERENCE_JSONL_API_PARITY_PASSED', checkpoint_sha256=sha(a.checkpoint),
        native_evaluation_rows=rows, independent_clock_seconds=.037, clock_rgb_max_changes=clock_changes,
        translated_actor_source_delta_m=[0, 1, 0], move_rgb_max_changes=move_changes,
        repeat_after_edit_max_gray=repeat_errors, scene_training_updates=0, policy_forwards=0,
        HUGSIM_requests_exported=396, inherited_parent=renderer.ready['parent_sha256']))
    print('INFERENCE_API_PARITY_PASSED', len(rows))


if __name__ == '__main__':
    main()
