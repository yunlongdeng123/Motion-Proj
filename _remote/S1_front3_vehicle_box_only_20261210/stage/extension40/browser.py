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
                for i in (0,len(series["raw"])//2,len(series["raw"])-1):
                    raw=inspect(i)
                    if width==1440:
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
                results.append(dict(width=width,stage=key,available_times=len(series["raw"])))
            page.select_option("#tri-method",methods[0]["key"])
            page.select_option("#tri-set","heldout")
            assert page.locator("#tri-seek").get_attribute("max")=="38"
            assert page.locator("#tri-views").evaluate("e=>e.getBoundingClientRect().width<=innerWidth")
            page.close()
        browser.close()
    assert not errors, errors
    proof=dict(browser="Chrome",checks=results,independent_pixel_check="all three cameras at first/middle/last frame",errors=errors)
    emit(REPORT/"continuation/browser.json",proof)
    print(proof)


if __name__=="__main__":
    check()
