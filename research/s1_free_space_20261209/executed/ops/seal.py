"""Freeze the independent training source and training-only free-space cache."""
import json
from pathlib import Path

import numpy as np

from prepare_workspace import ROOT, hash_file


def main():
    cache = ROOT/'free_space_cache'
    training = {raw for raw in range(199) if raw % 5 != 4}
    files = {int(p.stem):p for p in cache.glob('[0-9][0-9][0-9].npz')}
    assert set(files)==training,dict(missing=sorted(training-set(files)),extra=sorted(set(files)-training))
    counts={}
    for raw,path in sorted(files.items()):
        with np.load(path,allow_pickle=False) as value:
            xyz,weights,support=(value[key] for key in ('xyz','weight','support'))
            assert xyz.shape==(len(weights),3) and weights.shape==support.shape==(len(weights),),path
            assert np.isfinite(xyz).all() and np.isfinite(weights).all(),path
            assert np.issubdtype(support.dtype,np.integer) and (2<=support).all() and (support<=160).all(),path
            assert (0<weights).all() and (weights<=1).all(),path
            counts[str(raw)]=len(weights)
    assert sum(counts.values())>0
    paths = [*files.values(),*cache.glob('*.json'),
             ROOT/'config_C.json', ROOT/'protocol.json', ROOT/'experiment.json',
             ROOT/'evidence/shadow_evidence.json',ROOT/'checks/preparation.json',
             ROOT/'cache/road_map.npz',ROOT/'inputs/points3d.ply',ROOT/'inputs/explicit_timeline.json']
    paths += list((ROOT/'inputs').glob('points3d_dynamic_*.ply'))
    paths += list((ROOT/'cache').glob('road_target_*.npz'))
    for folder in ('code','base_code','engine','ops'):
        paths += list((ROOT/folder).rglob('*.py'))
    paths.append(ROOT/'ops/evaluation_spec.json')
    payload={str(path.relative_to(ROOT)):hash_file(path) for path in sorted(set(paths))}
    contract={'training_frames':sorted(training),'holdout_used_for_new_constraint':False,
              'free_space_count_by_raw':counts,'files':payload}
    serialized=json.dumps(contract,indent=2)
    target=ROOT/'checks/training_contract.json'
    if target.exists():
        assert target.read_text()==serialized,'The sealed files changed'
    else:
        target.write_text(serialized)
    print('SEALED',len(payload),hash_file(target),flush=True)


if __name__=='__main__':
    main()
