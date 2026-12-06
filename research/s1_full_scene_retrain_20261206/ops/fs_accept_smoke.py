"""Real600s GPU run + independent full-state replay + evaluation entry acceptance."""
import argparse
from pathlib import Path
from fs_common import load, write, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', required=True)
    p.add_argument('--replay', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    smoke, replay = Path(args.smoke), Path(args.replay)
    complete = load(smoke/'complete.json')
    assert complete['phase'] == 'smoke' and complete['elapsed_s'] >= 600 and complete['added_step'] >= 300
    assert sha(complete['checkpoint']) == complete['checkpoint_sha256']
    boundary = load(str(smoke/'boundary_000100.pt')+'.json')
    assert sha(smoke/'boundary_000100.pt') == boundary['sha256'] and boundary['added_step'] == 100
    original, repeated = load(smoke/'boundary_next_step.json'), load(replay/'next_step.json')
    assert original.keys() == repeated.keys()
    excluded = {'elapsed_s', 'allocated_peak_mib', 'reserved_peak_mib'}
    differences = {k: (original[k], repeated[k]) for k in original if k not in excluded and original[k] != repeated[k]}
    assert not differences, differences
    exact = load(replay/'exact_restore.json')
    assert exact['status'] == 'EXACT' and exact['checks'] > 0 and exact['step'] == 100
    assert load(smoke/'gradient_audit.json')['all_groups_nonzero'] is True
    for path in (smoke/'boundary_evaluation/metrics.json', smoke/'evaluation/metrics.json'):
        metrics = load(path)
        assert metrics['real_camera_rows'] == 9 and metrics['novel_probe_rows'] == 33
    result = dict(complete, status='GPU_SMOKE_ACCEPTED', replay_checks=exact['checks'],
                  next_step_loss_difference=0., replay_input_path=str(replay),
                  smoke_boundary_sha256=boundary['sha256'], smoke_updates_separate_from_formal=True,
                  evaluation_entry_passed=True, next_stage_entry='fs_train.py --phase formal --until5000; fresh original S1')
    write(args.output, result)


if __name__ == '__main__':
    main()
