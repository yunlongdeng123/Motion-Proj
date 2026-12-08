"""Check actual audit image switching and layout in installed Chrome."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208')
checks=[]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
    for width in [1440,780,375]:
        page=browser.new_page(viewport={'width':width,'height':1000});errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((BASE/'audit20k/index.html').as_uri())
        for raw in ['119','194']:
            page.select_option('#raw',raw)
            for camera in ['0','1','2']:
                page.select_option('#camera',camera)
                for reference in ['gt','5k']:
                    page.select_option('#reference',reference)
                    for mode in ['rgb','opacity','rgb_gaussians','rgb_sky','rgb_sky_blend']:
                        page.select_option('#mode',mode)
                        page.wait_for_function('[...document.images].every(i=>i.complete&&i.naturalWidth>0)')
                        assert page.locator('#right').evaluate('(i)=>[i.naturalWidth,i.naturalHeight]')==[480,320]
                        checks.append(dict(width=width,raw=raw,camera=camera,reference=reference,mode=mode))
        page.select_option('#raw','119');page.select_option('#camera','0');page.select_option('#mode','rgb');page.select_option('#reference','gt')
        page.wait_for_function('[...document.images].every(i=>i.complete&&i.naturalWidth>0)')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not errors,errors
        page.screenshot(path=str(BASE/'checks'/f'audit20k_{width}.png'),full_page=True);page.close()
    browser.close()
(BASE/'audit20k/browser_validation.json').write_text(json.dumps(dict(status='REAL_CHROME_PASSED',checks=checks),indent=2)+'\n')
print('AUDIT20K_REAL_CHROME_SWITCHES',len(checks))
