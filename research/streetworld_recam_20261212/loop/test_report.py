from pathlib import Path
from playwright.sync_api import sync_playwright
import json,math
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import functools,threading
p=Path(__file__).resolve().parents[3]/'deliverables/research/StreetWorld_ReCam_scene065_20261212'
summary={}
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(p)))
threading.Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as w:
    b=w.chromium.launch(channel='chrome',headless=True)
    for width in (1440,780,375):
        t=b.new_page(viewport={'width':width,'height':1080})
        issues=[];t.on('pageerror',lambda ex:issues.append(str(ex)))
        t.on('requestfailed',lambda r:issues.append(r.url+' '+str(r.failure)))
        t.goto((p/'index.html').as_uri())
        t.wait_for_function('document.querySelector("#rgb").dataset.frame==="r2-recam-46"')
        assert t.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        if width!=780:t.screenshot(path=str(Path(__file__).parent/f'check_{width}.png'))
        t.locator('#cases button').nth(4).click()
        t.wait_for_function('document.querySelector("#rgb").dataset.frame==="r2-blind-23"')
        assert '碰撞' in t.locator('#tele').inner_text()
        t.goto(f'http://127.0.0.1:{server.server_port}/index.html')
        t.wait_for_function('document.querySelector("#rgb").dataset.frame==="r2-recam-46"')
        t.locator('#boxes').check()
        assert t.locator('#examples button').count()==3
        for btn in t.locator('#examples button').all():
            btn.click()
            t.locator('#witness').evaluate('im=>im.decode()')
            assert t.locator('#witness').evaluate('im=>im.naturalWidth===832 && im.naturalHeight===480')
        result=t.evaluate("""async () => {
            let counts=0, views=0;
            for(const r of Object.keys(RUNS)){
              document.querySelectorAll('#versions button')[Object.keys(RUNS).indexOf(r)].click();
              for(let [j,k] of ['recam','brake','yield','native','blind','oracle'].entries()){
                document.querySelectorAll('#cases button')[j].click();
                let len=RUNS[r].scenes[k].length;
                for(let i=0;i<len;i++){
                  document.querySelector('#seek').value=i;
                  document.querySelector('#seek').dispatchEvent(new Event('input'));
                  let expect=[r,k,i].join('-'),canvas=document.querySelector('#rgb');
                  for(let n=0;n<300&&canvas.dataset.frame!==expect;++n)await new Promise(res=>setTimeout(res,8));
                  if(canvas.dataset.frame!==expect)throw Error(expect);
                  for(let c=0;c<3;c++){
                    let patch=canvas.getContext('2d').getImageData(c*416+145,106,12,12).data;
                    if(!patch.some((v,z)=>z%4!==3&&v>1))throw Error('blank '+expect);
                    views++;
                  }
                  counts++;
                }
              }
            }
            return {counts,views};}""")
        t.locator('#boxes').uncheck()
        t.locator('#cases button').first.click()
        t.locator('#prev').click();t.locator('#next').click()
        t.locator('#play').click(); t.wait_for_function("document.querySelector('#play').textContent==='暂停'")
        t.wait_for_timeout(350);t.locator('#play').click()
        assert not issues,issues
        summary[width]=result;t.close()
    b.close()
server.shutdown()
(p/'checks/browser.json').write_text(json.dumps(summary,indent=2))
print(summary)
