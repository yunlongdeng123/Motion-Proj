"""Test Qwen road writeback where A9 was visible before deletion and another layer appears after."""

import argparse

import numpy as np
from PIL import Image

from entry import HERE, read, sha, write


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_weight(directory, maps, name):
    path = directory/name
    assert sha(path)==maps[name]
    with Image.open(path) as image:
        assert image.mode=="L"
        return np.asarray(image)/255


def ramp(value, lo, hi):
    x = np.clip((value-lo)/(hi-lo),0,1)
    return x*x*(3-2*x)


def repair(root, row, directory, visibility, output):
    raw,role=row["raw"],row["role"]
    prefix=f"{role}_raw{raw:03}"
    name=f"{role}/raw{raw:03}.png"
    maps=visibility["maps"]
    base=rgb(root/"edited"/name)
    a9,before_other,after_other = (read_weight(directory,maps,f"{prefix}_{label}.png")
                                   for label in ("a9","before_other","after_other"))
    alpha=ramp(a9,.25,.65)*ramp(after_other,.35,.80)*(1-ramp(before_other,.12,.45))
    # Where deleting A9 reveals suspect geometry in another layer, use the same
    # Qwen road prediction used in the original writeback.
    with Image.open(root/"qwen/output"/name) as qwen:
        assert qwen.size==(1536,1024)
        road=np.asarray(qwen.convert("RGB").crop((0,69,1536,955)).resize((832,480),Image.Resampling.LANCZOS))
    result=np.rint(base.astype(np.float32)+alpha[...,None]*(road.astype(np.float32)-base)).astype(np.uint8)
    assert np.array_equal(base[alpha==0],result[alpha==0])
    assert np.array_equal(base[before_other>=.45],result[before_other>=.45])
    output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(result).save(output,compress_level=3)
    changed=alpha>0
    return dict(raw=raw,role=role,pixels_adjusted=int(changed.sum()),
                mean_strength=float(alpha[changed].mean()) if changed.any() else 0.0,
                strong_pixels=int((alpha>=.9).sum()),other_visible_rgb_unchanged=True,sha256=sha(output))


def main(full=False):
    selected=read(HERE/"selected.json")
    root=HERE/"video_pilot"/selected["sha256"][:16]
    index=read(root/"inputs.json")
    directory=root/("edit_visibility_full" if full else "edit_visibility")
    visibility=read(directory/"visibility.json")
    assert index["checkpoint_sha256"]==visibility["checkpoint_sha256"]==selected["sha256"]
    output=root/("edited_visibility" if full else "edited_visibility_pilot")
    if full:
        assert read(root/"qwen/all_complete.json")["calls"]==242
    metrics=[]
    for row in index["rows"]:
        name=f"{row['role']}_{row['raw']}"
        if name in visibility["observations"]:
            path=output/row["role"]/f"raw{row['raw']:03}.png"
            metrics.append(repair(root,row,directory,visibility["observations"][name],path))
    assert len(metrics)==(242 if full else 6)
    write(output/"comparison.json",dict(checkpoint_sha256=selected["sha256"],metrics=metrics,
          predictions_reused=len(metrics),visibility_sha256=sha(directory/"visibility.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true")
    main(parser.parse_args().full)
