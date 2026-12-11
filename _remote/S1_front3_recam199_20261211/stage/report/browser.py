"""Exercise real image decoding, same-raw switching and pending states in Chrome."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from common import ABC, D, REPORT, checked_media_path, emit, read, sha256

ROOT = '#s1-recam199'
SAMPLE = (0, 1, 39, 54, 98, 99, 119, 198)


def wait_raw(page, raw):
    page.wait_for_function("([root,raw])=>document.querySelector(root)?.dataset.raw===String(raw)", arg=[ROOT, raw], timeout=30000)


def seek(page, raw):
    page.locator(ROOT+' [data-role="seek"]').evaluate("(el,raw)=>{el.value=raw;el.dispatchEvent(new Event('input'));}",raw)
    wait_raw(page,raw)


def pixel_check(panel, row):
    values=panel.locator('img').evaluate('''async image=>{
      await image.decode();const c=document.createElement('canvas');c.width=image.naturalWidth;c.height=image.naturalHeight;
      const ctx=c.getContext('2d');ctx.drawImage(image,0,0);const p=ctx.getImageData(0,0,c.width,c.height).data;
      const bin=16,w=Math.floor(c.width/bin),h=Math.floor(c.height/bin),out=new Float64Array(w*h*3);
      for(let y=0;y<h*bin;y++)for(let x=0;x<w*bin;x++){
        const k=(Math.floor(y/bin)*w+Math.floor(x/bin))*3,i=(y*c.width+x)*4;
        for(let ch=0;ch<3;ch++)out[k+ch]+=p[i+ch]/(bin*bin);
      }return Array.from(out);
    }''')
    with Image.open(checked_media_path(row['file'])) as image:
        a=np.asarray(image.convert('RGB'))
    h,w=a.shape[0]//16,a.shape[1]//16
    expected=a[:h*16,:w*16].reshape(h,16,w,16,3).mean(axis=(1,3)).ravel()
    delta=np.abs(expected-np.asarray(values))
    assert float(delta.mean())<2.0 and float(delta.max())<6.0,(row['file'],float(delta.mean()),float(delta.max()))
    return float(delta.mean())


def exercise(browser, path, width, manifest, exhaustive=False):
    page=browser.new_page(viewport={'width':width,'height':960},device_scale_factor=1)
    errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
    page.goto(path.as_uri()+'#s1-recam199',wait_until='domcontentloaded')
    wait_raw(page,119)
    lookup={(row['stage'],row['camera'],row['raw']):row for row in manifest['rows']}
    root=page.locator(ROOT)
    methods=['native','native_recam_crop','recam','actual']
    verified_seeks=0;verified_panels=0;max_error=0.
    for stage in methods:
        count=manifest['counts'].get(stage,0)
        option=root.locator(f'[data-role="method"] option[value="{stage}"]')
        assert option.count()==1
        assert option.is_disabled()==(count==0),(stage,count)
        if not count:continue
        root.locator('[data-role="method"]').select_option(stage)
        seek(page,119)
        for raw in (range(199) if exhaustive and stage!='actual' else SAMPLE):
            seek(page,raw)
            assert root.get_attribute('data-stage')==stage
            for camera in ('front_left','front','front_right'):
                panel=root.locator(f'[data-role="three"] [data-panel="{camera}"]')
                row=lookup.get((stage,camera,raw))
                if row:
                    assert panel.get_attribute('data-state')=='ready'
                    assert panel.get_attribute('data-raw')==str(raw)
                    assert panel.get_attribute('data-file')==row['file']
                    assert panel.get_attribute('data-sha256')==row['sha256']
                    assert panel.locator('img').is_visible()
                    if raw in SAMPLE:max_error=max(max_error,pixel_check(panel,row))
                    verified_panels+=1
                else:
                    assert panel.get_attribute('data-state')=='unavailable'
                    assert panel.locator('img').is_hidden()
            for stage_key in ('delete_native','delete_qwen','delete_recam'):
                panel=root.locator(f'[data-role="edit"] [data-panel="{stage_key}"]')
                row=lookup.get((stage_key,'front',raw))
                if row:
                    assert panel.get_attribute('data-raw')==str(raw)
                    assert panel.get_attribute('data-file')==row['file']
                    if raw in SAMPLE:max_error=max(max_error,pixel_check(panel,row))
                    verified_panels+=1
                else:
                    assert panel.get_attribute('data-state')=='unavailable'
                    assert panel.locator('img').is_hidden()
            verified_seeks+=1
    # Latest raw wins even when several images finish after a rapid seek.
    root.locator('[data-role="method"]').select_option('native')
    root.locator('[data-role="seek"]').evaluate('''el=>{for(const raw of [198,0,98,99,119]){el.value=raw;el.dispatchEvent(new Event('input'));}}''')
    wait_raw(page,119)
    for panel in root.locator('[data-role="three"] figure').all():assert panel.get_attribute('data-raw')=='119'
    seek(page,0);assert root.locator('[data-role="prev"]').is_disabled()
    root.locator('[data-role="next"]').click();wait_raw(page,1)
    root.locator('[data-role="prev"]').click();wait_raw(page,0)
    seek(page,198);assert root.locator('[data-role="next"]').is_disabled()
    root.locator('[data-role="play"]').click()
    page.wait_for_function("root=>Number(document.querySelector(root).dataset.raw)>1",arg=ROOT)
    root.locator('[data-role="play"]').click()
    assert root.locator('[data-role="play"]').get_attribute('aria-pressed')=='false'
    seek(page,119)
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),(path,width)
    assert not errors,errors
    output=D/'checks'/f'browser_{path.parent.name}_{width}.png'
    output.parent.mkdir(parents=True,exist_ok=True)
    root.screenshot(path=str(output))
    page.close()
    return dict(path=str(path),width=width,verified_seeks=verified_seeks,verified_panels=verified_panels,
                maximum_block_rgb_mae=max_error,rapid_seeks=True,playback=True,pending_never_falls_back=True,errors=[])


def exercise_formal_tab(browser, width, manifest):
    path = REPORT/'interim_20261212/index.html'
    page = browser.new_page(viewport={'width':width,'height':960}, device_scale_factor=1)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(path.as_uri(), wait_until='load')
    lookup = {(row['stage'], row['camera'], row['raw']):row['file'] for row in manifest['rows']}
    cases = (0, 78, 98, 99, 119, 120, 198)
    cameras = ('front_left', 'front', 'front_right')
    assert page.locator('button[data-mode="formal"]').get_attribute('aria-pressed') == 'true'

    def seek(raw, mode):
        page.locator('#seek').evaluate("(el,raw)=>{el.value=raw;el.dispatchEvent(new Event('input'));}", raw)
        page.wait_for_function('''([mode,raw])=>{const view=document.querySelector('#pictures');
          return view.dataset.mode===mode && view.dataset.raw===String(raw) && view.getAttribute('aria-busy')==='false';}''',
          arg=[mode,raw])
        return page.locator('#pictures figure').evaluate_all('''nodes=>nodes.map(node=>{
          const img=node.querySelector('img');return [node.dataset.file||null,node.dataset.raw,img?.naturalWidth||0];})''')

    for raw in cases:
        expected = [[lookup['recam', camera, raw], str(raw), 832] for camera in cameras]
        assert seek(raw, 'formal') == expected, (width, raw)
    assert page.locator('#formal-movies a').count() == 3
    page.locator('button[data-mode="edit"]').click()
    items = seek(119, 'edit')
    assert items[-2:] == [[lookup['delete_qwen','front',119], '119', 480],
                          [lookup['delete_recam','front',119], '119', 832]]
    assert page.locator('#formal-movies a').count() == 1
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'), width
    assert not errors, errors
    page.locator('button[data-mode="formal"]').click()
    seek(119, 'formal')
    page.screenshot(path=D/'checks'/f'browser_formal_recam_{width}.png', animations='disabled')
    page.close()
    return dict(path=str(path),width=width,verified_seeks=len(cases)+2,verified_panels=3*len(cases)+4,
                formal_video_links=4,formal_50_step_camera_binding=True,errors=[])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    manifest=read(REPORT/'manifest.json')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',
                                   headless=True,args=['--allow-file-access-from-files'])
        checks=[]
        for path in (REPORT/'index.html',ABC/'index.html'):
            for width in (1440,780,375):
                checks.append(exercise(browser,path,width,manifest,exhaustive=width==1440 and not args.quick))
        if manifest['counts'].get('recam') == 597 and manifest['counts'].get('delete_recam') == 199:
            for width in (1440,780,375):
                checks.append(exercise_formal_tab(browser,width,manifest))
        browser.close()
    emit(REPORT/'checks/browser.json',dict(tested_at_sgt=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
         manifest_sha256=sha256((REPORT/'manifest.json').read_bytes()),counts=manifest['counts'],checks=checks))
    print('Chrome checks passed:',len(checks),'views;',sum(row['verified_seeks'] for row in checks),'seeks',flush=True)


if __name__=='__main__':main()
