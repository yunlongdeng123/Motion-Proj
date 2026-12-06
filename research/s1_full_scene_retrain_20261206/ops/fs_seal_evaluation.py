"""Freeze image evidence before the Codex/user visual verdict is entered."""
import argparse
from pathlib import Path
from fs_common import sha, load, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evaluation', required=True)
    p.add_argument('--checkpoint', required=True)
    args = p.parse_args()
    root = Path(args.evaluation)
    assert load(str(args.checkpoint)+'.json')['sha256'] == sha(args.checkpoint)
    assert load(root/'metrics.json')['checkpoint_sha256'] == sha(args.checkpoint)
    rows = [dict(path=x.name, sha256=sha(x)) for x in sorted(root.iterdir()) if x.is_file() and x.name not in ('evidence_manifest.json', 'visual_review.template.json')]
    write(root/'evidence_manifest.json', dict(files=rows, checkpoint_sha256=sha(args.checkpoint)))
    write(root/'visual_review.template.json', dict(status='PENDING_IMAGE_REVIEW', reviewer=None,
        checkpoint_sha256=sha(args.checkpoint), evidence_sha256=sha(root/'evidence_manifest.json'),
        sky_continuous=None, trees_poles_stable=None, road_stable=None,
        observed_vehicle_surfaces_stable=None, human_verdict=None,
        unknown_vehicle_surfaces='A9 has no measured full side/front; inspect and report separately', notes=[]))


if __name__ == '__main__':
    main()
