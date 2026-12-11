"""Check the delivered local PNGs and the standalone Git preview in real Chrome."""

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from deliver import ABC, D, REPORT, emit, read


DEST = REPORT / "continuation"
PAGE = DEST / "video_review.html"
MEDIA = DEST / "video_media"
CASES = ("keep", "delete_a9_qwen")


def wait_frame(tab, raw, scope, media, condition):
    tab.wait_for_function("""([raw,scope,media,condition]) => {
      const d=document.getElementById('clock').dataset;
      return d.raw===String(raw) && d.scope===scope && d.media===media && d.condition===condition;
    }""", arg=[raw, scope, media, condition], timeout=15000)


def seek(tab, raw, scope, media, condition):
    tab.locator("#seek").evaluate("(e,raw)=>{e.value=raw;e.dispatchEvent(new Event('input'));}",raw)
    wait_frame(tab, raw, scope, media, condition)


def check_pixels(tab, raw, scope, media, condition):
    canvases = tab.locator("[data-panel]:visible canvas")
    assert canvases.count() == (4 if scope == "eval" else 2)
    if media == "native":
        name = f"raw{raw:03}.png"
        if scope == "clip":
            paths = [MEDIA / "decoded_mp4" / case / name for case in CASES]
        else:
            paths = [MEDIA / "recam" / case / "formal50/evaluation" / name for case in CASES]
            paths += [MEDIA / "target" / f"raw{raw:03}_keep.png", MEDIA / (
                f"target/raw{raw:03}_delete.png" if condition == "deleted" else f"edited_visibility/target/{name}")]
        hashes = canvases.evaluate_all("""cs => Promise.all(cs.map(async c => {
          const data=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
          const digest=await crypto.subtle.digest('SHA-256',data);
          return Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('');
        }))""")
        for path, output_hash in zip(paths,hashes):
            with Image.open(path) as frame:
                assert hashlib.sha256(frame.convert("RGBA").tobytes()).hexdigest()==output_hash,(scope,raw,path)
    else:
        # A different WebP decoder can round RGB by one. Compare 20x20-pixel cell means.
        bins = canvases.evaluate_all("""cs=>cs.map(c=>{
          if(c.width!==520||c.height!==300) throw Error('Incorrect preview dimensions');
          const p=c.getContext('2d').getImageData(0,0,520,300).data,b=new Float64Array(26*15*3);
          for(let y=0;y<300;y++)for(let x=0;x<520;x++){
            const k=(Math.floor(y/20)*26+Math.floor(x/20))*3,i=(y*520+x)*4;
            for(let ch=0;ch<3;ch++) b[k+ch]+=p[i+ch]/400;
          }return Array.from(b);
        })""")
        tiles = [0,1] if scope == "clip" else [2,3,4,6 if condition == "deleted" else 5]
        with Image.open(MEDIA / "preview" / f"raw{raw:03}.webp") as frame:
            for tile, values in zip(tiles, bins):
                x,y=520*(tile%2),300*(tile//2)
                region = np.asarray(frame.crop((x,y,x+520,y+300)).convert("RGB"))
                expected = region.reshape(15,20,26,20,3).mean(axis=(1,3)).ravel()
                assert np.abs(expected-values).mean()<1.0,(scope,raw,tile)


def exercise(browser, page_path, width, media, exhaustive):
    tab=browser.new_page(viewport={"width":width,"height":920})
    errors=[]
    tab.on("pageerror",lambda e:errors.append(str(e)))
    tab.goto(page_path.as_uri()+"#eval-119",wait_until="domcontentloaded")
    wait_frame(tab,119,"eval",media,"qwen")
    count=0
    for scope, start, end in (("eval",104,143),("clip",64,184)):
        tab.locator("#"+scope).click()
        frames=list(range(start,end+1)) if exhaustive else [start,119,end]
        for raw in frames:
            seek(tab,raw,scope,media,"qwen")
            check_pixels(tab,raw,scope,media,"qwen")
            count+=1
        assert tab.locator("#next").is_disabled()
        if scope=="eval":
            tab.select_option("#condition","deleted")
            for raw in (frames if exhaustive else [119]):
                seek(tab,raw,scope,media,"deleted")
                check_pixels(tab,raw,scope,media,"deleted")
                count+=1
            tab.select_option("#condition","qwen")
        seek(tab,start,scope,media,"qwen")
        assert tab.locator("#prev").is_disabled()
        tab.locator("#next").click()
        wait_frame(tab,start+1,scope,media,"qwen")
        tab.locator("#prev").click()
        wait_frame(tab,start,scope,media,"qwen")
        tab.locator("#play").click()
        tab.wait_for_function("n=>Number(document.getElementById('clock').dataset.raw)>n",arg=start)
        tab.locator("#play").click()
        assert tab.locator("#play").get_attribute("aria-pressed")=="false"
    tab.locator("#seek").evaluate("""e=>{for(const n of [184,65,143,100,119]){
      e.value=n;e.dispatchEvent(new Event('input'));}}""")
    wait_frame(tab,119,"clip",media,"qwen")
    check_pixels(tab,119,"clip",media,"qwen")
    tab.locator('a[href="#eval-119"]').click()
    wait_frame(tab,119,"eval",media,"qwen")
    assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for a in tab.locator('a[href$=".mp4"]').all():
        info=a.evaluate("""async a=>{
          const v=document.createElement('video');v.muted=true;
          const ready=new Promise((ok,fail)=>{v.onloadeddata=ok;v.onerror=fail;});
          v.src=a.href;await ready;
          const seeked=new Promise((ok,fail)=>{v.onseeked=ok;v.onerror=fail;});
          v.currentTime=11.95;await seeked;
          return [v.videoWidth,v.videoHeight,v.duration,v.currentTime];
        }""")
        assert info[:2]==[832,480] and abs(info[2]-12.1)<.001 and abs(info[3]-11.95)<.001
    assert not errors,errors
    tab.close()
    return dict(width=width,media=media,verified_seeks=count,rapid_seek=True,mp4_seeks=2)


def check_portable_native(browser, root, spec):
    path=root/spec["file"]
    path.parent.mkdir(parents=True,exist_ok=True)
    os.link((ABC/spec["file"]).resolve(),path)
    for name in ("index.html","s1_three_view.css","s1_three_view_data.js","s1_three_view_status.js","s1_three_view.js"):
        (root/name).write_bytes((ABC/name).read_bytes())
    refs=[]
    with subprocess.Popen(["ffmpeg","-nostdin","-v","error","-threads","2","-i",str(path),"-pix_fmt","rgb24",
                           "-f","rawvideo","pipe:1"],stdout=subprocess.PIPE) as ff:
        for _ in range(199):
            a=np.frombuffer(ff.stdout.read(1440*320*3),np.uint8).reshape(320,3,480,3).transpose(1,0,2,3)
            refs.append(a.reshape(3,20,16,30,16,3).mean(axis=(2,4)).ravel())
        assert not ff.stdout.read(1) and ff.wait(timeout=30)==0
    tab=browser.new_page(viewport={"width":1440,"height":920})
    tab.goto((root/"index.html").as_uri()+"#s1-three-view",wait_until="domcontentloaded")
    tab.wait_for_function("document.querySelector('#tri-views').dataset.media==='mp4'")
    assert tab.locator("#tri-mp4").get_attribute("href")==spec["file"]
    observed=[]
    for i in range(199):
        tab.locator("#tri-seek").evaluate("(e,i)=>{e.value=i;e.dispatchEvent(new Event('input'));}",i)
        tab.wait_for_function("i=>document.querySelector('#tri-views').dataset.raw===String(i)",arg=i)
        observed.append(tab.locator("#tri-views canvas").evaluate_all("""cs=>cs.flatMap(c=>{
          const p=c.getContext('2d').getImageData(0,0,480,320).data,b=new Float64Array(30*20*3);
          for(let y=0;y<320;y++)for(let x=0;x<480;x++){
            const k=((y>>4)*30+(x>>4))*3,i=(y*480+x)*4;
            for(let ch=0;ch<3;ch++) b[k+ch]+=p[i+ch]/256;
          }return Array.from(b);
        })"""))
    tab.select_option("#tri-set","heldout")
    assert tab.locator("#tri-seek").get_attribute("max")=="38"
    tab.close()
    refs=np.asarray(refs);observed=np.asarray(observed)
    errors=np.abs(refs-observed).mean(axis=1)
    # Correct the decoder's constant per-channel offset when identifying the
    # matching frame in this near-stationary sequence.
    bias=(observed-refs).reshape(199,-1,3).mean(axis=(0,1))
    aligned=(observed.reshape(199,-1,3)-bias).reshape(199,-1)
    match=[int(np.abs(refs-row).mean(axis=1).argmin()) for row in aligned]
    assert match==list(range(199)) and errors.max()<2.0, (sum(j==i for i,j in enumerate(match)),errors.max())
    return dict(frames=199,cameras=3,independent_ffmpeg_frame_matches=199,max_binned_rgb_mae=float(errors.max()),
                per_channel_browser_bias=bias.tolist(),video_sha256=spec["sha256"])


def check_final():
    selected=read(DEST / "selected.json")
    frames=read(DEST / "video_frames.json")
    chrome=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    with tempfile.TemporaryDirectory(dir=D) as tmp, sync_playwright() as pw:
        # Test an actual media-only checkout, with no full-resolution PNGs or D-drive junction.
        portable=Path(tmp)
        (portable / PAGE.name).write_bytes(PAGE.read_bytes())
        assets=[r["file"] for r in frames["portable"]["frames"]]
        assets += [f"recam/{case}/formal50/result.mp4" for case in CASES]
        for name in assets:
            path=portable/"video_media"/name
            path.parent.mkdir(parents=True,exist_ok=True)
            os.link((MEDIA/name).resolve(),path)
        browser=pw.chromium.launch(executable_path=str(chrome),args=["--allow-file-access-from-files"])
        checks=[]
        for width in (1440,780,375):
            checks.append(exercise(browser,PAGE,width,"native",width==1440))
        checks.append(exercise(browser,portable/PAGE.name,1440,"preview",True))
        checks.append(exercise(browser,portable/PAGE.name,375,"preview",False))
        native_preview=check_portable_native(browser,portable,frames["three_view_preview"])
        browser.close()
    emit(DEST/"video_browser.json",dict(checkpoint_sha256=selected["sha256"],camera="CAM_FRONT",panel_count=4,
         evaluation_frames=40,clip_frames=121,default_raw=119,checks=checks,portable_three_view=native_preview,errors=[]))
    print("Chrome checks",checks,flush=True)


if __name__=="__main__":
    check_final()
