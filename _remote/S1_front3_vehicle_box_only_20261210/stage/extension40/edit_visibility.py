"""Measure which visible actor weights are protecting the deleted vehicle's residual pixels."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from entry import HERE, ROOT, read, sha, write
from video_inputs import DEST, inspect, scaled_camera


def run(full=False):
    import torch

    sys.path.insert(0,str(ROOT/"review"))
    from screen_geometry import DIAG, STANDARD, load_pinned
    audit = load_pinned("edit_visibility_audit", DIAG)
    native = load_pinned("edit_visibility_rgb", STANDARD)
    query, _ = inspect()
    selected = read(HERE/"selected.json")
    checkpoint = Path(selected["checkpoint"])
    assert sha(checkpoint)==selected["sha256"]
    step = selected["step"]
    root = DEST/selected["sha256"][:16]
    inputs = read(root/"inputs.json")
    assert inputs["checkpoint_sha256"]==selected["sha256"]
    assert read(root/"qwen/pilot_complete.json")["calls"]==6
    exported = root/("edit_visibility_full" if full else "edit_visibility")
    exported.mkdir(exist_ok=True)
    receipt = exported/"visibility.json"
    if receipt.is_file():
        saved=read(receipt)
        assert saved["checkpoint_sha256"]==selected["sha256"]
        assert len(saved["observations"])==(242 if full else 6)
        for row in saved["observations"].values():
            assert all(sha(exported/name)==digest for name,digest in row["maps"].items())
        return
    output = {}
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        scratch = Path(tmp)
        trainer, isolated, transform = audit.frozen_runtime(ROOT,scratch)
        setup = scratch/"setup"
        setup.mkdir()
        args = SimpleNamespace(method="SH",phase="formal",output=str(setup),until=step,resume=str(checkpoint),
              shared=False,min_seconds=0,shadow_geometry="R",shadow_objective="domain",evaluate_only=True,
              full_interface=False,checkpoint_only=True)
        with isolated:
            _,bundle,_,counters,_,restored,_ = trainer.setup(args,setup,write_restore_probe=False)
        assert restored == step == counters["optimizer_updates"]
        bundle.set_step(step)
        for model in (bundle.dynamic,bundle.static):
            model.optimizer.state.clear()
        with torch.no_grad():
            for row in inputs["rows"]:
                if not full and row["raw"] not in (104,119,143):
                    continue
                raw,role=row["raw"],row["role"]
                q=query[raw]
                key = "pose0" if role=="source" else "pose1"
                cam = scaled_camera(bundle.scene.get_physical(raw,"CAM_FRONT"),q,q[key],transform,bundle.scale)
                keep = bundle.render(cam,aux=False)
                deleted = bundle.render(cam,delete=10,aux=False)
                for label,data in (("keep",keep),("delete",deleted)):
                    path=root/row["names"][label]
                    assert sha(path)==row["files"][row["names"][label]]
                    with Image.open(path) as rgb:
                        assert np.array_equal(np.asarray(rgb),native.rgb(data["render"]))
                index=trainer.ACTORS.index(10)
                a9=keep["feature"][5+index].cpu().numpy()
                keep_all=keep["feature"][5:].sum(0).cpu().numpy()
                after_other=deleted["feature"][5:].sum(0).cpu().numpy()
                mask=(a9>.3)&(after_other>.8)
                measures=dict(a9_on_after_other=int(mask.sum()), maps={})
                for name,array in (("a9",a9),("before_other",keep_all-a9),("after_other",after_other)):
                    name=f"{role}_raw{raw:03}_{name}.png"
                    Image.fromarray(np.rint(np.clip(array,0,1)*255).astype("uint8")).save(exported/name)
                    measures["maps"][name]=sha(exported/name)
                if role=="source" and raw==119:
                    measures["probes"]=[dict(x=x,y=y,a9=float(a9[y,x]),other_keep=float(keep_all[y,x]-a9[y,x]),
                                   other_delete=float(after_other[y,x])) for x,y in ((414,335),(414,349),(393,347),(414,359),(414,379))]
                output[f"{role}_{raw}"]=measures
    assert len(output)==(242 if full else 6)
    write(receipt,dict(step=step,checkpoint_sha256=selected["sha256"],
          observations=output,optimizer_updates=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true")
    run(parser.parse_args().full)
