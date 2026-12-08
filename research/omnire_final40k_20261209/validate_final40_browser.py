"""Real offline Chrome verification of final comparisons and video controls."""
import json
from playwright.sync_api import sync_playwright
from build_lateral40_report import REPORT, write


def main():
    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe', headless=True)
        for width in [1440, 780, 375]:
            page = browser.new_page(viewport=dict(width=width, height=1000))
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto((REPORT / 'index.html').as_uri())
            count = 0
            for raw in [4, 39, 119, 134, 170, 194]:
                page.select_option('#raw', str(raw))
                for cam in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
                    page.select_option('#camera', cam)
                    views = ['lat-2','lat-1','lat-0.5','lat-0.25','lat-0.1','yaw+0','lat+0.1','lat+0.25','lat+0.5','lat+1','lat+2'] if width == 1440 else ['yaw+0', 'lat-1', 'lat+1']
                    for view in views:
                        page.select_option('#pose', view)
                        for model in ['omnire25', 'omnire5', 'hugsim', 's1', 'added5k']:
                            page.select_option('#right_model', model)
                            page.locator('#right_img').evaluate('(im)=>im.decode()')
                            assert page.locator('#right_img').evaluate('(im)=>im.naturalWidth===480&&im.naturalHeight===320')
                        page.locator('#left_img').evaluate('(im)=>im.decode()')
                        assert page.locator('#left_img').evaluate('(im)=>im.naturalWidth===480&&im.naturalHeight===320')
                        count += 1
            page.select_option('#raw', '119')
            page.select_option('#camera', 'CAM_FRONT')
            page.select_option('#pose', 'yaw+0')
            page.select_option('#right_model', 'actual')
            page.locator('#right_img').evaluate('(im)=>im.decode()')
            page.locator('#next').click()
            assert page.locator('#right_model').input_value() == 'omnire25'
            page.locator('#slider').fill('10')
            page.locator('#slider').dispatch_event('input')
            assert page.locator('#pose').input_value() == 'lat+2'
            page.locator('#previous').click()
            assert page.locator('#pose').input_value() == 'lat+1'
            page.select_option('#right_model', 'omnire25')
            page.locator('#right_img').evaluate('(im)=>im.decode()')
            page.wait_for_function('[video_native,video_lateral].every(v=>v.readyState>=1)')
            duration = page.evaluate('[video_native,video_lateral].map(v=>v.duration)')
            assert all(abs(d-19.9) < .01 for d in duration)
            page.locator('#play_pair').click()
            page.wait_for_function('[video_native,video_lateral].every(v=>!v.paused&&v.currentTime>.3)')
            drift = page.evaluate('Math.abs(video_native.currentTime-video_lateral.currentTime)')
            assert drift < .25
            page.locator('#pause_pair').click()
            assert page.evaluate('[video_native,video_lateral].every(v=>v.paused)')
            page.locator('#restart_pair').click()
            assert page.evaluate('[video_native,video_lateral].every(v=>v.currentTime===0)')
            assert not errors, errors
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            page.screenshot(path=str(REPORT / f'layout_{width}.png'), full_page=True)
            page.locator('#left_img').scroll_into_view_if_needed()
            page.screenshot(path=str(REPORT / f'viewer_{width}.png'))
            records.append(dict(width=width, camera_pose_combinations=count, reference_models=5,
                                video_durations=duration, video_drift_s=drift, errors=errors, horizontal_overflow=False))
            page.close()
        version = browser.version
        browser.close()
    result = dict(status='REAL_CHROME_PASSED', browser_version=version, offline=True, records=records)
    write(REPORT / 'browser_validation.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
