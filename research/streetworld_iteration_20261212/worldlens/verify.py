"""Local UI and numerical integrity checks; do not contact external pages."""
from pathlib import Path
import json,hashlib,re
from playwright.sync_api import sync_playwright
W=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256((W/f).read_bytes()).hexdigest()
def load(name):return json.loads((W/(name+'.json')).read_bytes())
def main():
    checks={}
    for k,v in load('evidence_sha256').items():
        assert sha(k)==v,k
    assert load('status')['completed']=='mix'
    assert load('check_run1')['n']==199 and load('check_match1')['n']==81
    assert load('smoke_ok')['error']==0.0
    assert load('matched_summary')['n']==243
    for k in ['missing','unequal','nonfinite']:
        assert not load('weights')[k]
    for j in ['arena_reference','arena_closed','closed_warp01','closed_warp02','closed_warp03','closed_live01','arena_run1']:
        a=load(j);assert a['code_sha']==sha('score_calculator.py')
        for v in a['runs'].values():
            if v['rc'] is not None:assert abs(v['ads']-v['rc']*v['scores']['pdms'])<1e-12
            assert v['anchors']>0
    data=(W/'index.html').read_text('utf8')
    for ln in re.findall(r'href="([^"]+)"',data):
        if not ln.startswith('https://'):assert (W/ln).is_file()
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True)
        for width in (1440,780,375):
            page=browser.new_page(viewport=dict(width=width,height=950))
            errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto((W/'index.html').as_uri())
            page.wait_for_load_state('load')
            r=page.evaluate('''() => {
              const pick = selector=>Array.from(document.querySelectorAll(selector));
              return {
                tables:pick("table").map(t=>t.querySelectorAll('tbody tr').length),
                components:pick("figure span").length,
                cols:pick("svg rect").length, width:document.documentElement.scrollWidth,
                disclaimer:document.querySelector('main').lastElementChild.innerText.slice(0,4),
                clipped:pick("figure span,h1,h2,p").filter(e=>e.scrollHeight>e.clientHeight+1).length
              }
            }''')
            assert r['tables']==[4,3,5,6,7] and r['cols']==30 and r['disclaimer']=='免责声明'
            assert r['width']<=width and r['components']==8 and not r['clipped'] and not errors,r
            checks[width]=r
            page.close()
        version=browser.version
        browser.close()
    receipt=dict(chromium=version,views=checks,sha256=sha('index.html'),check_files=len(load('evidence_sha256')))
    print(receipt)
    (W/'ui_check.json').write_text(json.dumps(receipt,indent=2)+'\n','utf8')
if __name__=='__main__':main()
