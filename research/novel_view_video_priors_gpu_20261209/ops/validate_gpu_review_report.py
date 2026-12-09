from pathlib import Path
import json
from playwright.sync_api import sync_playwright
HERE=Path(__file__).resolve().parent
REPORT=HERE.parents[1]/'deliverables/research/ReCamDriving_scene065_key40_20261209'
MEDIA=Path('D:/worldsim_artifacts/ReCamDriving_scene065_key40_20261209/media')
def main():
 rows=[]
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
  for width in [1440,780,375]:
   page=browser.new_page(viewport=dict(width=width,height=1000));errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto((REPORT/'index.html').as_uri())
   for case in ['right-1','right+1','right-2','right+2']:
    page.select_option('#case',case)
    page.wait_for_function('document.querySelector("video").readyState>=1')
    assert page.locator('#video').evaluate('(v)=>Math.abs(v.duration-4)<.01')
    for raw in [104,119,134,143]:
     page.select_option('#raw',str(raw))
     for checked in [False,True]:
      page.locator('#envelope').set_checked(checked);page.locator('#image').evaluate('(im)=>im.decode()')
      assert page.locator('#image').evaluate('(im)=>im.naturalWidth===1664&&im.naturalHeight===504')
   assert not errors and page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
   page.screenshot(path=str(MEDIA/f'layout_{width}.png'),full_page=True)
   rows.append(dict(width=width,images=32,video_duration_s=4,errors=errors));page.close()
  browser.close()
 (REPORT/'browser_validation.json').write_text(json.dumps(dict(status='REAL_CHROME_PASSED',rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
