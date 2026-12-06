"""真实Chrome离线布局、图像解码与相机/位姿切换验证。"""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]


def main():
    chrome = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
    payload = json.loads((HERE / 'viewer_data.json').read_text(encoding='utf-8'))
    images = [f'results/{model}/{p["raw"]:03}_{p["case"]}_{c["camera"]}.png'
              for model in ['s1', 'added5k', 'hugsim'] for p in payload['packets'] for c in p['cameras']]
    assert len(images) == 1134 and len(set(images)) == 1134
    receipts = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chrome, headless=True)
        for width in [1440, 780, 375]:
            page = browser.new_page(viewport=dict(width=width, height=1000), device_scale_factor=1)
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.goto((HERE / 'index.html').as_uri(), wait_until='load')
            page.locator('#left_img').evaluate('(im)=>im.decode()')
            page.locator('#right_img').evaluate('(im)=>im.decode()')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            if width == 1440:
                decoded = page.evaluate('''async paths=>{let n=0;for(let i=0;i<paths.length;i+=24){await Promise.all(paths.slice(i,i+24).map(async src=>{let im=new Image();im.src=src;await im.decode();if(im.naturalWidth!==480||im.naturalHeight!==320)throw Error(src);n++}))}return n}''', images)
                assert decoded == 1134
            checks = 0
            for raw in [4, 39, 119, 134, 170, 194]:
                page.select_option('#raw', str(raw))
                for camera in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
                    page.select_option('#camera', camera)
                    for mode in ['lateral', 'yaw', 'orbit']:
                        page.select_option('#mode', mode)
                        choices = page.locator('#case option').evaluate_all('(options)=>options.map(x=>x.value)')
                        for case in dict.fromkeys([choices[0], choices[len(choices)//2], choices[-1]]):
                            page.select_option('#case', case)
                            for b in ['hugsim', 's1', 'added5k']:
                                page.select_option('#right', b)
                                page.locator('#right_img').evaluate('(im)=>im.decode()')
                                assert page.locator('#right_img').evaluate('(im)=>im.naturalWidth===480&&im.naturalHeight===320')
                            page.locator('#left_img').evaluate('(im)=>im.decode()')
                            assert '实际光心位移' in page.locator('#pose').inner_text()
                            checks += 1
            page.select_option('#raw', '119'); page.select_option('#camera', 'CAM_FRONT')
            page.select_option('#mode', 'lateral'); page.select_option('#case', 'lat+0.5')
            page.select_option('#left', 'hugsim'); page.select_option('#right', 'added5k')
            page.locator('#right_img').evaluate('(im)=>im.decode()')
            page.screenshot(path=str(HERE / f'layout_{width}.png'), full_page=True)
            page.locator('#left_img').scroll_into_view_if_needed()
            page.screenshot(path=str(HERE / f'viewer_{width}.png'))
            assert not errors
            receipts.append(dict(viewport=width, interactive_states=checks, all_1134_native_images_decoded=width == 1440,
                                 page_errors=errors, horizontal_overflow=False))
            page.close()
        version = browser.version
        browser.close()
    result = dict(status='REAL_CHROME_PASSED', browser_version=version, rows=receipts,
                  all_native_images_decoded=1134, report_mode='offline file://', training_updates=0)
    (HERE / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
