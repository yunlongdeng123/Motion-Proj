from pathlib import Path
from playwright.sync_api import sync_playwright
import json
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208/audit20k');rows=[]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,args=['--enable-unsafe-swiftshader'])
    for width in [1440,375]:
        page=browser.new_page(viewport={'width':width,'height':900});errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((BASE/'near_sky_geometry/gaussians_3d.html').as_uri())
        page.wait_for_function('window.Plotly&&document.querySelector(".js-plotly-plot")&&document.querySelector("canvas")')
        count=page.evaluate('document.querySelector(".js-plotly-plot")._fullData[0].x.length');assert count==1769
        page.evaluate('Plotly.relayout(document.querySelector(".js-plotly-plot"),{"scene.camera.eye":{x:1,y:-2,z:.7}})')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth');assert not errors,errors
        rows.append(dict(width=width,points=count,plotly_camera_relayout=True));page.close()
    browser.close()
(BASE/'near_sky_geometry/browser_3d_validation.json').write_text(json.dumps(dict(status='REAL_CHROME_PASSED',checks=rows,engineering_retry='First validator read source x.length; current Plotly encodes NumPy arrays. Correct check uses rendered _fullData x.length; no plot change.'),indent=2)+'\n')
print('NEAR_SKY_3D_BROWSER_PASSED',rows)
