"""Verify final interactive report in real Chrome at three viewport sizes."""
from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import json
import sys
import threading

WORKSPACE = Path(__file__).resolve().parents[3]
HERE = WORKSPACE/'deliverables/research/S1_full_scene_retrain_20261206'


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    sys.path.insert(0, str(WORKSPACE/'_remote/S1_full_scene_retrain_20261206/cpu_deps'))
    from pyflakes.api import checkPath
    from pyflakes.reporter import Reporter
    stream = io.StringIO()
    scripts = ['build_results.py', 'review_and_replay_cpu.py', 'verify_final_report.py']
    count = sum(checkPath(str(Path(__file__).parent/name), Reporter(stream, stream)) for name in scripts)
    assert count == 0, stream.getvalue()
    from playwright.sync_api import sync_playwright
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Quiet, directory=str(HERE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    layouts = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel='chrome', headless=True, args=['--disable-gpu'])
            version = browser.version
            for width, height in [(1440, 1000), (780, 900), (375, 812)]:
                page = browser.new_page(viewport=dict(width=width, height=height))
                errors, failed = [], []
                page.on('pageerror', lambda e: errors.append(str(e)))
                page.on('response', lambda r: failed.append(r.url) if r.status >= 400 else None)
                page.goto(f'http://127.0.0.1:{server.server_port}/index.html', wait_until='networkidle')
                page.locator('img').evaluate_all('(es)=>Promise.all(es.map(e=>e.decode()))')
                count = page.evaluate('''async()=>{
                  let count=0;
                  for (const r of [...raw.options]) for (const c of [...camera.options])
                  for (const v of [...pose.options]) for (const e of [...edit.options]) {
                    raw.value=r.value; camera.value=c.value; pose.value=v.value; edit.value=e.value;
                    L.value='s1'; R.value='added5k'; draw();
                    await Promise.all([$('left_image').decode(),$('right_image').decode()]);
                    if(!$('left_image').naturalWidth||!$('right_image').naturalWidth)throw Error('empty image');
                    R.value='hugsim'; draw(); await $('right_image').decode(); count++;
                  }
                  raw.value='119';camera.value='CAM_FRONT';pose.value='yaw+15';edit.value='delete';
                  L.value='s1';R.value='added5k';draw();
                  await Promise.all([$('left_image').decode(),$('right_image').decode()]);return count;
                }''')
                assert count == 396
                before = page.locator('#case').input_value()
                page.locator('#next').click()
                assert page.locator('#case').input_value() != before
                page.locator('#previous').click()
                assert page.locator('#case').input_value() == before
                page.locator('#position').fill('0')
                assert page.locator('#case').input_value() == 'yaw+0'
                page.locator('#case').select_option('yaw+15')
                page.locator('img').evaluate_all('(es)=>Promise.all(es.map(e=>e.decode()))')
                links = page.locator('a[href]:not([href^="http"])').evaluate_all('(es)=>es.map(e=>e.getAttribute("href"))')
                missing = [x for x in links if not (HERE/x.split('#')[0]).is_file()]
                overflow = page.evaluate('document.documentElement.scrollWidth>innerWidth')
                canvas = page.locator('#bev').evaluate('e=>Array.from(e.getContext("2d").getImageData(0,0,e.width,e.height).data).some(v=>v>0)')
                assert not errors and not failed and not missing and not overflow and canvas
                page.screenshot(path=str(HERE/f'review/layout_final_{width}.png'), full_page=True)
                layouts.append(dict(width=width, height=height, states=count, rendered_models=3,
                     image_combinations=count*3, page_errors=errors, failed_requests=failed,
                     missing_links=missing, page_overflow=overflow, canvas_nonempty=canvas))
                print('CHROME_VIEWPORT_PASSED', width, count, flush=True)
                page.close()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    result = dict(status='FINAL_REPORT_CHROME_PASSED', browser='Chrome '+version, layouts=layouts,
                  code_lint='pyflakes:0 for three final report/review/verification scripts',
                  html_sha256=hashlib.sha256((HERE/'index.html').read_bytes()).hexdigest())
    (HERE/'final_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('FINAL_REPORT_VERIFIED', sum(x['image_combinations'] for x in layouts))


if __name__ == '__main__':
    main()
