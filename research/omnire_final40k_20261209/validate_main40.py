"""Check only the newly added 40K stage in the existing workbench."""
from playwright.sync_api import sync_playwright
from build_lateral40_report import MAIN, REPORT, write


def main():
    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe', headless=True)
        for width in [1440, 780, 375]:
            page = browser.new_page(viewport=dict(width=width, height=1000))
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.goto((MAIN / 'index.html').as_uri())
            page.select_option('#stage', '40k')
            count = 0
            for raw in [4, 39, 119, 134, 170, 194]:
                page.select_option('#raw', str(raw))
                for camera in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
                    page.select_option('#camera', camera)
                    poses = page.locator('#pose option').evaluate_all('(es)=>es.map(e=>e.value)') if width == 1440 else ['yaw+0','lat-1','lat+1']
                    for pose in poses:
                        page.select_option('#pose', pose)
                        modes = page.locator('#mode option').evaluate_all('(es)=>es.map(e=>e.value)')
                        for mode in modes:
                            page.select_option('#mode', mode)
                            for side in ['left','right']:
                                page.locator('#'+side).evaluate('(im)=>im.decode()')
                                assert page.locator('#'+side).evaluate('(im)=>im.naturalWidth===480&&im.naturalHeight===320')
                            count += 1
            assert not errors, errors
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            records.append(dict(width=width, checked_image_pairs=count, errors=errors))
            page.close()
        browser.close()
    result = dict(status='REAL_CHROME_NEW_40K_STAGE_PASSED', records=records)
    write(REPORT / 'main_viewer_validation.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
