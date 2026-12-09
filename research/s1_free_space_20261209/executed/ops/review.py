"""Read a frozen S1 checkpoint and export only selected images and metrics."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT.parent / 'shadow_takeover_20261201'
REVIEW_FRAMES = [4,9,17,24,29,39,44,49,50,84,89,94,119,184,194]
HELPER = ROOT.parent/'closed_loop_pre_gpu_20261202/native/native_backend.py'


def load_helper():
    spec = importlib.util.spec_from_file_location('frozen_backend_helpers',HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_run(source, out, checkpoint, phase):
    out.mkdir(parents=True)
    setup = out/'setup'
    setup.mkdir()
    helpers = load_helper()
    if source==ORIGINAL:
        scratch = Path(tempfile.mkdtemp(prefix='reference_',dir=out))
        train = helpers.import_runtime(helpers.private_runtime(source,scratch))
        scene_module = sys.modules['scene']
        loader = scene_module.readWaymoInfo_add

        def isolated_loader(args):
            original = Path(args.source_path).resolve()
            private = helpers.private_inputs(original,scratch/'inputs')
            options = copy.deepcopy(args)
            options.source_path = str(private)
            result = loader(options)
            assert np.allclose(np.loadtxt(private/'transform_matrix.txt'),
                               np.loadtxt(original/'transform_matrix.txt'),rtol=0,atol=1e-7)
            return result

        context = patch.object(scene_module,'readWaymoInfo_add',isolated_loader)
    else:
        from contextlib import nullcontext
        sys.path.insert(0,str(source/'code'))
        import train
        context = nullcontext()
    cli = SimpleNamespace(method='SH',phase=phase,until=10000,
                          shadow_geometry='R',shadow_objective='domain',
                          resume=str(checkpoint),shared=False)
    with context,patch.object(train,'save',lambda *a,**k: None):
        _,bundle,_,counters,_,step,_ = train.setup(cli,setup)
    assert step==counters['optimizer_updates']
    return bundle,step,counters


@torch.no_grad()
def output_images(bundle,folder,raws):
    from research_evaluate import png
    for raw in raws:
        camera = bundle.scene.get(raw)
        current = bundle.render(camera,aux=False)
        assert torch.isfinite(current['render']).all(), raw
        images = folder/f'{raw:03}'
        images.mkdir(parents=True)
        png(images/'joint.png',current['render'])
        enabled = bundle.shadow_enabled
        try:
            bundle.shadow_enabled = False
            static = bundle.independent(camera,0)
        finally:
            bundle.shadow_enabled = enabled
        png(images/'static_base.png',static['rgb']+(1-static['alpha'])*current['env_rgb'])
        if raw in (4,24,29,39,44,49):
            png(images/'unlit_joint.png',bundle.render(camera,aux=False,shadow_override=False)['render'])
        if raw in (39,44):
            png(images/'delete_a17.png',bundle.render(camera,delete=18,aux=False)['render'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--expected-step',type=int,required=True)
    parser.add_argument('--phase',default='formal',choices=('formal','smoke','replay'))
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--probes-only',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    bundle,step,counters = frozen_run(ORIGINAL if args.reference else ROOT,args.out,args.checkpoint,args.phase)
    assert step==args.expected_step
    from research_evaluate import evaluate
    from common import sha
    bundle.out = args.out
    output_images(bundle,args.out/'frames',[4,9,44,49] if args.probes_only else REVIEW_FRAMES)
    if not args.probes_only:
        from review_lineage import run
        run(bundle,args.out/'lineage_review.json',ROOT/'ops/evaluation_spec.json')
    evaluate(bundle,step,frames=[4,9,44,49] if args.probes_only else None)
    report = {'checkpoint':str(args.checkpoint),'sha256':sha(args.checkpoint),'step':step,
              'reference':args.reference,'source_checkpoint_optimizer_updates':counters['optimizer_updates'],
              'new_optimizer_updates':0,'validation_count':4 if args.probes_only else 39}
    (args.out/'review_receipt.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
