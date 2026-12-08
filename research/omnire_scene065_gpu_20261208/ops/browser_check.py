"""在真实 Chrome 中核验深色报告、共同帧段与媒体切换。"""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
BASE=Path(__file__).resolve().parents[1]
def main():
    results=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
        for width in [1440,780,375]:
            page=browser.new_page(viewport={'width':width,'height':1000});errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto((BASE/'index.html').as_uri())
            page.wait_for_function('Array.from(document.querySelectorAll("video")).every(v=>v.readyState>=2)')
            assert page.locator('h1').inner_text()=='OmniRe 同场景验证准备'
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            for case in ['ego_left','insert_truck','remove_vehicle']:
                page.select_option('#case',case)
                page.wait_for_function('Array.from(document.querySelectorAll("video")).every(v=>v.readyState>=2)')
                metadata=page.locator('video').evaluate_all('(els)=>els.map(v=>({duration:v.duration,w:v.videoWidth,h:v.videoHeight}))')
                assert abs(metadata[0]['duration']-9)<.05 and abs(metadata[1]['duration']-8.1)<.05
                for frame in [0,40,80]:
                    page.locator('#frame').evaluate('(e,f)=>{e.value=f;e.dispatchEvent(new Event("input"))}',frame)
                    page.wait_for_function('(f)=>Array.from(document.querySelectorAll("video")).every(v=>!v.seeking&&Math.abs(v.currentTime-f/10)<.03)',arg=frame)
                    assert page.locator('#time').inner_text()==f'第 {frame} / 80 帧'
                results.append(dict(width=width,case=case,seek_frames=[0,40,80],metadata=metadata))
            page.select_option('#case','ego_left')
            page.wait_for_function('Array.from(document.querySelectorAll("video")).every(v=>v.readyState>=2)')
            page.locator('#frame').evaluate('(e)=>{e.value=40;e.dispatchEvent(new Event("input"))}')
            page.wait_for_function('Array.from(document.querySelectorAll("video")).every(v=>!v.seeking)')
            out=BASE/'checks';out.mkdir(exist_ok=True)
            page.screenshot(path=str(out/f'chrome_{width}.png'),full_page=True)
            assert not errors,errors
            page.close()
        browser.close()
    (BASE/'browser_validation.json').write_text(json.dumps(dict(status='REAL_CHROME_LAYOUT_AND_MEDIA_PASSED',
        widths=[1440,780,375],cases=results,global_horizontal_overflow=False,javascript_errors=[]),indent=2)+'\n')
    print('CHROME_PASSED',len(results),'case-width combinations')
if __name__=='__main__':main()
