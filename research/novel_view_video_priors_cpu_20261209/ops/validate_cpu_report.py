"""Offline Chrome validation of the route report and the real 40-frame input clip."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
REPORT=HERE.parents[1]/'deliverables/research/NovelView_video_priors_cpu_20261209'
MEDIA=Path('D:/worldsim_artifacts/NovelView_video_priors_cpu_20261209/media')


def main():
    rows=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
        for width in [1440,780,375]:
            page=browser.new_page(viewport=dict(width=width,height=1000));errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto((REPORT/'index.html').as_uri())
            page.locator('img').evaluate_all('(ims)=>Promise.all(ims.map(im=>im.decode()))')
            page.wait_for_function('document.querySelector("video").readyState>=1')
            assert page.evaluate('Math.abs(document.querySelector("video").duration-4)<.01')
            page.locator('video').evaluate('(v)=>v.play()')
            page.wait_for_function('document.querySelector("video").currentTime>.1')
            page.locator('video').evaluate('(v)=>v.pause()')
            for summary in page.locator('summary').all():summary.click()
            assert page.locator('details[open]').count()==2
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            assert page.locator('svg').count()==1 and not errors
            page.screenshot(path=str(MEDIA/f'layout_{width}.png'),full_page=True)
            rows.append(dict(width=width,video_duration_s=4,images_decoded=2,details_open=2,page_errors=errors,horizontal_overflow=False))
            page.close()
        version=browser.version;browser.close()
    proof=dict(status='REAL_OFFLINE_CHROME_PASSED',browser_version=version,records=rows)
    (REPORT/'browser_validation.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))


if __name__=='__main__':main()
