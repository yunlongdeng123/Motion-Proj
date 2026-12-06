"""Archive replay, static checks and actual Chrome layout verification."""
from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import sys
import io
import hashlib
import tarfile
import threading
from fs_common import load, sha, write

HERE = Path(__file__).resolve().parent.parent
WORKSPACE = HERE.parents[2]


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    sys.path.insert(0, str(WORKSPACE/'_remote/S1_full_scene_retrain_20261206/cpu_deps'))
    from pyflakes.api import checkPath
    from pyflakes.reporter import Reporter
    output = io.StringIO()
    reporter = Reporter(output, output)
    count = 0
    for path in sorted((HERE/'ops').glob('*.py')):
        count += checkPath(str(path), reporter)
    assert count == 0, output.getvalue()
    ready = load(HERE/'cpu_ready.json')
    assert ready['bundle_sha256'] == sha(HERE/'execution_bundle.tar.gz')
    rows = load(HERE/'execution_bundle_manifest.json')['files']
    with tarfile.open(HERE/'execution_bundle.tar.gz') as archive:
        for row in rows:
            content = archive.extractfile(row['path']).read()
            assert hashlib.sha256(content).hexdigest() == row['sha256'] == sha(HERE/row['path'])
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
                links = page.locator('a[href]:not([href^="http"])').evaluate_all('(es)=>es.map(e=>e.getAttribute("href"))')
                missing = [x for x in links if not (HERE/x.split('#')[0]).is_file()]
                overflow = page.evaluate('document.documentElement.scrollWidth>innerWidth')
                assert not errors and not failed and not missing and not overflow
                page.screenshot(path=str(HERE/f'layout_{width}.png'), full_page=True)
                layouts.append(dict(width=width, height=height, page_errors=errors, failed_requests=failed,
                    missing_links=missing, page_overflow=overflow, decoded_images=page.locator('img').count()))
                page.close()
            browser.close()
    finally:
        server.shutdown(); server.server_close()
    result = dict(status='PASSED', code_lint='pyflakes:0', bundle_members_verified=len(rows),
        bundle_sha256=sha(HERE/'execution_bundle.tar.gz'), html_sha256=sha(HERE/'index.html'),
        browser='Chrome '+version, layouts=layouts, GPU_training_started=False, SSH_calls=0, power_actions=0)
    write(HERE/'verification.json', result)
    manifest = [dict(path=p.relative_to(HERE).as_posix(), sha256=sha(p), bytes=p.stat().st_size)
                for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name != 'cpu_manifest.json']
    write(HERE/'cpu_manifest.json', dict(status='LOCAL_CPU_PREPARATION_VERIFIED', files=manifest))
    print('CPU_DELIVERY_VERIFIED', len(rows), 'bundle members;', len(layouts), 'Chrome viewports')


if __name__ == '__main__':
    main()
