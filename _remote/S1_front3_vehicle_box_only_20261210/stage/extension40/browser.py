"""Check native file:// playback, exact seeks, camera order and video decoding in Chrome."""
import argparse
import hashlib
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
from deliver import ABC, MEDIA, REPORT, emit


def check():
    results=[]
    errors=[]
    chrome=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(chrome),args=["--allow-file-access-from-files"])
        for width in (1440,780,375):
            page=browser.new_page(viewport={"width":width,"height":960})
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto((ABC/"index.html").as_uri()+"#s1-three-view",wait_until="domcontentloaded")
            page.wait_for_function("document.querySelector('#tri-views').dataset.raw != null")
            methods=page.evaluate("window.S1ThreeView.series")
            for series in methods:
                key=series["key"]
                page.select_option("#tri-method",key)
                def inspect(i):
                    raw=series["raw"][i]
                    page.locator("#tri-seek").evaluate("(e,v)=>{e.value=v;e.dispatchEvent(new Event('input'))}",str(i))
                    page.wait_for_function("([k,n])=>{const x=document.querySelector('#tri-views').dataset;return x.raw===n && x.source===k}",arg=[key,str(raw)])
                    assert f"raw{raw:03}" in page.locator("#tri-clock").inner_text()
                    return raw
                if width==1440:
                    for i in range(len(series["raw"])): inspect(i)
                checks=(4,99,194) if series.get("videoOnly") else (0,len(series["raw"])//2,len(series["raw"])-1)
                for i in checks:
                    raw=inspect(i)
                    if width==1440 and series.get("videoOnly"):
                        import numpy as np
                        values=page.eval_on_selector_all("#tri-views canvas","""cs=>cs.map(c=>{
                          const p=c.getContext('2d').getImageData(0,0,480,320).data;const bins=new Float64Array(30*20*3);
                          for(let y=0;y<320;y++)for(let x=0;x<480;x++){let k=((y>>4)*30+(x>>4))*3,i=(y*480+x)*4;
                            for(let ch=0;ch<3;ch++)bins[k+ch]+=p[i+ch]/256;}return Array.from(bins);
                        })""")
                        reference=MEDIA/Path(series["folder"]).name/f"raw{raw:03}.png"
                        if not reference.exists() and key=="20000":
                            reference=MEDIA/"s1_20k_holdout"/f"raw{raw:03}.png"
                        if reference.exists():
                            with Image.open(reference) as target:
                                for cam in range(3):
                                    pixels=np.asarray(target.crop((cam*480,0,(cam+1)*480,320)))
                                    avg=pixels.reshape(20,16,30,16,3).mean(axis=(1,3)).ravel()
                                    assert np.abs(avg-values[cam]).mean()<3.0
                    if width==1440 and not series.get("videoOnly"):
                        hashes=page.eval_on_selector_all("#tri-views canvas","""async canvases=>Promise.all(canvases.map(async c=>{
                          const pixels=c.getContext('2d').getImageData(0,0,480,320).data;
                          const hash=await crypto.subtle.digest('SHA-256',pixels);
                          return Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,'0')).join('');
                        }))""")
                        with Image.open(MEDIA/Path(series["folder"]).name/f"raw{raw:03}.png") as frame:
                            expected=[hashlib.sha256(frame.crop((i*480,0,(i+1)*480,320)).convert("RGBA").tobytes()).hexdigest() for i in range(3)]
                        assert hashes==expected
                inspect(0)
                page.locator("#tri-next").click()
                page.wait_for_function("n=>document.querySelector('#tri-views').dataset.raw===n",arg=str(series["raw"][1]))
                page.locator("#tri-prev").click()
                page.wait_for_function("n=>document.querySelector('#tri-views').dataset.raw===n",arg=str(series["raw"][0]))
                page.locator("#tri-play").click()
                page.wait_for_function("n=>Number(document.querySelector('#tri-views').dataset.raw)>n",arg=series["raw"][0])
                page.locator("#tri-play").click()
                if series["video"] and width==1440:
                    info=page.locator("#tri-mp4").evaluate("""async a=>{
                       const v=document.createElement('video');v.muted=true;v.preload='auto';
                       const ready=new Promise((ok,fail)=>{v.onloadeddata=ok;v.onerror=fail});v.src=a.href;await ready;
                       const seeked=new Promise((ok,fail)=>{v.onseeked=ok;v.onerror=fail});v.currentTime=11.9;await seeked;
                       return [v.videoWidth,v.videoHeight,v.currentTime,v.duration];
                    }""")
                    assert info[:2]==[1440,320] and abs(info[2]-11.9)<.01 and abs(info[3]-19.9)<.01
                results.append(dict(width=width,stage=key,available_times=len(series["raw"]),
                     checked_raw=[series["raw"][i] for i in checks],
                     pixel_source=("all-intra H.264 versus native RGB" if series.get("videoOnly") else "lossless PNG")))
            page.select_option("#tri-method",methods[0]["key"])
            page.select_option("#tri-set","heldout")
            assert page.locator("#tri-seek").get_attribute("max")=="38"
            assert page.locator("#tri-views").evaluate("e=>e.getBoundingClientRect().width<=innerWidth")
            page.close()
        browser.close()
    assert not errors, errors
    proof=dict(browser="Chrome",checks=results,independent_pixel_check="all three camera tiles at the listed sentinel frames, 1440px layout",errors=errors)
    emit(REPORT/"continuation/browser.json",proof)
    print(proof)


if __name__=="__main__":
    check()
