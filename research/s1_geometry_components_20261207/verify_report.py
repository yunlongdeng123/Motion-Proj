"""真实 Chrome：图像解码、四组交互与三维 WebGL 查看器。"""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parents[1]


def main():
    paths=json.loads((HERE/'image_paths.json').read_text())
    rows=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,
            args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        for width in [1440,780,375]:
            page=b.new_page(viewport=dict(width=width,height=1000),device_scale_factor=1)
            errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto((HERE/'index.html').as_uri(),wait_until='load')
            page.evaluate('async()=>await window.plotReady')
            decoded=0
            if width==1440:
                decoded=page.evaluate('''async paths=>{let n=0;for(let i=0;i<paths.length;i+=20)await Promise.all(paths.slice(i,i+20).map(async src=>{let im=new Image();im.src=src;await im.decode();if(im.naturalWidth!==480||im.naturalHeight!==320)throw Error(src);n++}));return n}''',paths)
                assert decoded==300
            checks=0;plots=0
            for model in ['s1','added5k']:
                page.select_option('#model',model)
                for raw in ['119','194']:
                    page.select_option('#raw',raw)
                    for kind in ['depth_full','std_full','depth_static','depth_actor10','std_actor10','full']:
                        page.select_option('#depth_kind',kind)
                        page.locator('#depth_grid img').evaluate_all('(a)=>Promise.all(a.map(x=>x.decode()))');checks+=1
                    for case in ['yaw+0','lat-1','lat+1']:
                        page.select_option('#case',case)
                        page.locator('#sh_grid img').evaluate_all('(a)=>Promise.all(a.map(x=>x.decode()))');checks+=1
                    for actor in ['actor10','actor8']:
                        page.select_option('#actor',actor)
                        for kind in ['only','contribution','static_only','static_raw','static_env','static_contribution','static_alphaT']:
                            page.select_option('#instance_kind',kind)
                            page.locator('#instance_grid img').evaluate_all('(a)=>Promise.all(a.map(x=>x.decode()))');checks+=1
                    if width==1440:
                        for shape in ['road','static','actor10','actor8']:
                            page.select_option('#shape',shape)
                            for style in ['both','centers','axes']:
                                page.select_option('#shape_style',style)
                                page.evaluate('async()=>await window.plotReady')
                                assert page.locator('#plot canvas').count()>0
                                assert page.evaluate('document.getElementById("plot").data[0].x.length>0')
                                plots+=1
            page.select_option('#model','added5k');page.select_option('#raw','119')
            page.select_option('#shape','actor10');page.select_option('#shape_style','both')
            page.evaluate('async()=>await window.plotReady')
            page.locator('#plot').scroll_into_view_if_needed();page.wait_for_timeout(400)
            page.screenshot(path=str(HERE/f'shape_view_{width}.png'))
            page.screenshot(path=str(HERE/f'layout_{width}.png'),full_page=True)
            page.locator('#reset_plot').click();page.evaluate('async()=>await window.plotReady')
            assert not errors
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            rows.append(dict(width=width,interactive_image_states=checks,plot_states=plots,image_paths_decoded=decoded,errors=errors,horizontal_overflow=False))
            page.close()
        version=b.version;b.close()
    result=dict(status='REAL_CHROME_PASSED',browser_version=version,offline=True,webgl='SwiftShader actual rendered canvas',rows=rows)
    (HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
