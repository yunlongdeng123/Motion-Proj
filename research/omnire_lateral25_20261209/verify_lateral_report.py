"""核对横移工作台的离线图片、机位切换与移动布局。"""
from pathlib import Path
import json

from playwright.sync_api import sync_playwright

WORK = Path('C:/Users/dengyunlong/Desktop/worldsim_cursor')
REPORT = WORK/'deliverables/research/OmniRe_lateral_25k_20261208'


def main():
    records = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe', headless=True)
        for width in [1440, 780, 375]:
            page = browser.new_page(viewport=dict(width=width, height=1000))
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto((REPORT/'index.html').as_uri(), wait_until='load')
            for name in ['left_img', 'right_img']:
                page.locator('#'+name).evaluate('(image)=>image.decode()')
            count = 0
            for raw in [4, 39, 119, 134, 170, 194]:
                page.select_option('#raw', str(raw))
                for cam in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
                    page.select_option('#camera', cam)
                    cases = ['yaw+0', 'lat-0.25', 'lat+0.25', 'lat-1', 'lat+1', 'lat-2', 'lat+2'] if width == 1440 else ['yaw+0', 'lat-1', 'lat+1']
                    for case in cases:
                        page.select_option('#pose', case)
                        for model in ['omnire5', 'added5k', 's1', 'hugsim']:
                            page.select_option('#right_model', model)
                            page.locator('#right_img').evaluate('(image)=>image.decode()')
                            assert page.locator('#right_img').evaluate('(image)=>image.naturalWidth===480&&image.naturalHeight===320')
                        page.locator('#left_img').evaluate('(image)=>image.decode()')
                        assert page.locator('#left_img').evaluate('(image)=>image.naturalWidth===480&&image.naturalHeight===320')
                        count += 1
            page.select_option('#raw', '119')
            page.select_option('#camera', 'CAM_FRONT')
            page.select_option('#pose', 'yaw+0')
            page.select_option('#right_model', 'actual')
            page.locator('#right_img').evaluate('(image)=>image.decode()')
            page.locator('#next').click()
            assert page.locator('#right_model').input_value() == 'omnire5'
            page.locator('#slider').fill('10')
            page.locator('#slider').dispatch_event('input')
            assert page.locator('#pose').input_value() == 'lat+2'
            page.locator('#previous').click()
            assert page.locator('#pose').input_value() == 'lat+1'
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
            assert not errors
            page.select_option('#right_model', 'omnire5')
            page.locator('#right_img').evaluate('(image)=>image.decode()')
            page.screenshot(path=str(REPORT/f'layout_{width}.png'), full_page=True)
            page.locator('#left_img').scroll_into_view_if_needed()
            page.screenshot(path=str(REPORT/f'viewer_{width}.png'))
            records.append(dict(width=width, tested_camera_pose_combinations=count,
                                reference_models=4, errors=errors, horizontal_overflow=False))
            page.close()
        version = browser.version
        browser.close()
    result = dict(status='REAL_CHROME_PASSED', browser_version=version, offline=True, records=records)
    (REPORT/'browser_validation.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
