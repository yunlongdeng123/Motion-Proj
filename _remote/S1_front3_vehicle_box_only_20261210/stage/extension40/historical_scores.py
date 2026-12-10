"""Measure 5K, 10K and 20K on identical valid RGB windows in the archived native renders."""
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

from entry import HERE, ROOT, read, sha, write
from render import CAMERAS, masked_ssim


def main():
    cv2.setNumThreads(1)
    config=read(ROOT/"config_C.json")
    viewfile=Path(config["front3_views"])
    assert sha(viewfile)==config["front3_views_sha256"]
    views={(r["raw"],r["camera"]):r for r in read(viewfile)}
    output={}
    for step in (5000,10000,20000):
        state=read(ROOT/("extension20/state.json" if step==20000 else "state.json"))
        directory=Path(state["paired_reports"][str(step)]).parent/"trial"
        manifest=read(directory/"manifest.json")
        data=[]
        for r in manifest["rows"]:
            view=views[r["raw"],r["camera"]]
            assert r["raw"] % 5 == 4 and not view["train"]
            with Image.open(view["valid"]) as f: valid=np.asarray(f)>0
            rgb=[]
            for field,digest in (("image","sha256"),("actual","actual_sha256")):
                assert sha(directory/r[field])==r[digest]
                with Image.open(directory/r[field]) as f: rgb.append(np.asarray(f.convert("RGB")))
            a,b=rgb
            mse=np.square(a[valid].astype(np.float64)-b[valid]).mean()
            assert abs(-10*np.log10(mse/255**2)-r["valid_psnr_db"])<1e-9 and valid.sum()==r["valid_pixels"]
            data.append(dict(raw=r["raw"],camera=r["camera"],psnr=r["valid_psnr_db"],ssim=masked_ssim(a,b,valid)))
        assert len({(r["raw"],r["camera"]) for r in data})==117
        summary={}
        for group in ("all",*CAMERAS):
            rows=[r for r in data if group=="all" or r["camera"]==group]
            summary[group]={m:float(np.mean([r[m] for r in rows])) for m in ("psnr","ssim")}
        output[str(step)]=dict(sha256=manifest["binding"]["source_checkpoint_sha256"],summary=summary,rows=data)
    write(HERE/"historical_scores.json",output)


if __name__=="__main__":
    main()
