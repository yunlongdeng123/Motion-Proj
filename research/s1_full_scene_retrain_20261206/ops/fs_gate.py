"""Assemble real metrics and a bound image review into the added5K continuation gate."""
import argparse
from pathlib import Path
import numpy as np
from fs_common import load, write, sha, CAMERAS, continuation_gate, PARENT_SHA


def assemble(baseline, current, checkpoint_sha):
    values = dict(current['values'])
    pairs = []
    for cohort in ('regression39', 'incremental20'):
        b = {c: {k: np.mean([r[k] for r in baseline['rows'] if r['camera'] == c and r['cohort'] == cohort]) for k in ('psnr', 'background_psnr', 'lpips')} for c in CAMERAS}
        n = {c: {k: np.mean([r[k] for r in current['rows'] if r['camera'] == c and r['cohort'] == cohort]) for k in ('psnr', 'background_psnr', 'lpips')} for c in CAMERAS}
        pairs.append(dict(front_psnr_drop_db=b[CAMERAS[0]]['psnr']-n[CAMERAS[0]]['psnr'],
                          front_background_psnr_drop_db=b[CAMERAS[0]]['background_psnr']-n[CAMERAS[0]]['background_psnr'],
                          front_lpips_increase=n[CAMERAS[0]]['lpips']-b[CAMERAS[0]]['lpips'],
                          left_psnr_gain_db=n[CAMERAS[1]]['psnr']-b[CAMERAS[1]]['psnr'],
                          right_psnr_gain_db=n[CAMERAS[2]]['psnr']-b[CAMERAS[2]]['psnr'],
                          left_lpips_ratio=n[CAMERAS[1]]['lpips']/b[CAMERAS[1]]['lpips'],
                          right_lpips_ratio=n[CAMERAS[2]]['lpips']/b[CAMERAS[2]]['lpips']))
    for k in pairs[0]:
        values[k] = float(min(x[k] for x in pairs) if k.endswith('gain_db') else max(x[k] for x in pairs))
    return dict(current, checkpoint_sha256=checkpoint_sha, values=values, camera_cohort_deltas=pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--baseline', required=True)
    p.add_argument('--current', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--visual-review', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    baseline, current = load(args.baseline), load(args.current)
    assert baseline['added_step'] == 0 and baseline['real_camera_rows'] == 177
    assert baseline['parent_sha256'] == current['parent_sha256'] == PARENT_SHA
    assert baseline['inputs_ready_sha256'] == current['inputs_ready_sha256']
    checkpoint_sha = sha(args.checkpoint)
    assert current['checkpoint_sha256'] == checkpoint_sha and baseline['checkpoint_sha256'] == PARENT_SHA
    sidecar = load(str(args.checkpoint)+'.json')
    assert sidecar['sha256'] == checkpoint_sha and sidecar['phase'] == 'formal'
    assert sidecar['added_step'] == current['added_step']
    visual = load(args.visual_review)
    # Review binds a manifest of the actual PNG/fields/metric bundle.
    evidence = Path(args.current).parent/'evidence_manifest.json'
    assert sha(evidence) == visual.get('evidence_sha256')
    assert load(evidence)['checkpoint_sha256'] == checkpoint_sha
    for row in load(evidence)['files']:
        assert sha(evidence.parent/row['path']) == row['sha256'], row['path']
    measured = assemble(baseline, current, checkpoint_sha)
    result = continuation_gate(measured, visual, checkpoint_sha, sidecar['added_step'])
    result.update(metrics=measured, baseline_sha256=sha(args.baseline), current_sha256=sha(args.current),
                  visual_sha256=sha(args.visual_review), evidence_sha256=sha(evidence))
    write(args.output, result)
    print(result['status'])


if __name__ == '__main__':
    main()
