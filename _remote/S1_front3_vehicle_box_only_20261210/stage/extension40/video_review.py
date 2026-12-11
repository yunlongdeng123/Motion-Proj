"""Build the front-camera novel-view report from the verified video delivery receipts."""

from html import escape
import json
from pathlib import Path

from deliver import D, REPORT, emit, link_directory, read, write


DEST = REPORT / "continuation"
PAGE = DEST / "video_review.html"
RAW_START, RAW_STOP = 104, 143


def build_final():
    selected = read(DEST / "selected.json")
    checkpoint = selected["sha256"]
    local = D / "video_review" / checkpoint[:16]
    link_directory(local, DEST / "video_media")
    metrics = read(DEST / "video_metrics.json")
    assessment = read(DEST / "video_assessment.json")
    frames = read(DEST / "video_frames.json")
    assert all(d["checkpoint_sha256"] == checkpoint for d in (metrics, assessment, frames))
    assert assessment["reviewed"]["paired_evaluation_frames"] == 40 and metrics["checked_qwen_inputs"] == 242
    assert metrics["changed_outside_writeback_pixels"] == 0 and not assessment["road_completion"]["accepted"]
    for case, data in frames["cases"].items():
        assert data["mp4_sha256"] == metrics["video_sha256"][case] and len(data["frames"]) == 121
    spec = frames["portable"]
    assert spec["tile_size"] == [520, 300] and [r["raw"] for r in spec["frames"]] == list(range(64, 185))
    from deliver import digest
    for frame in spec["frames"]:
        assert digest((local / frame["file"]).read_bytes()) == frame["sha256"]
    dif = metrics["mean"]["keep_delete_mae"]
    temporal = metrics["mean"]["adjacent_a9_mae"]
    values = dict(STEP=str(selected["step"] // 1000), A9=f"{dif['a9']:.2f}", OTHER=f"{dif['other']:.2f}",
                  OUTSIDE=f"{dif['outside_target_writeback']:.2f}", CHECKED=f"{metrics['checked_outside_pixels']:,}",
                  TEMP_Q=f"{temporal['qwen']:.2f}", TEMP_E=f"{temporal['delete_a9_qwen']:.2f}")
    template = Path(__file__).with_name("final_video_report.html").read_text(encoding="utf8")
    for key, value in values.items():
        assert "__" + key + "__" in template
        template = template.replace("__" + key + "__", value)
    write(PAGE, template.encode("utf8"))


def build():
    selected = read(DEST/"selected.json")
    checkpoint = selected["sha256"]
    local = D/"video_review"/checkpoint[:16]
    link_directory(local, DEST/"video_media")
    keep = read(DEST/"video_keep_delivery.json")
    assert keep["checkpoint_sha256"] == checkpoint and keep["verified_video"]["nb_read_frames"] == "121"
    paths = {"native": "target/raw{raw}_keep.png", "keep": "recam/keep/formal50/evaluation/raw{raw}.png"}
    labels = {"native": "原生 S1 · 保留车辆", "keep": "ReCamDriving · 保留车辆"}
    videos = {"keep": "recam/keep/formal50/result.mp4"}
    edited_file = DEST/"video_delete_a9_qwen_delivery.json"
    if edited_file.exists():
        edited = read(edited_file)
        assert edited["checkpoint_sha256"] == checkpoint and edited["verified_video"]["nb_read_frames"] == "121"
        paths["qwen"] = "edited_visibility/target/raw{raw}.png"
        paths["edit"] = "recam/delete_a9_qwen/formal50/evaluation/raw{raw}.png"
        labels["qwen"] = "原生删除 + Qwen 回填"
        labels["edit"] = "ReCamDriving · 删除 A9"
        videos["edit"] = "recam/delete_a9_qwen/formal50/result.mp4"
    for raw in range(RAW_START, RAW_STOP + 1):
        for pattern in paths.values():
            assert (local / pattern.format(raw=raw)).is_file()
    figures = "".join(f'<figure><figcaption>{escape(labels[k])}</figcaption><img alt="{escape(labels[k])}" width="832" height="480"></figure>' for k in paths)
    links = "".join(f'<a href="video_media/{p}">{escape(labels[k])} · 121 帧 MP4</a>' for k,p in videos.items())
    payload = json.dumps({"paths":paths,"start":RAW_START,"stop":RAW_STOP})
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>S1 正前视横移逐帧对照</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0c151f;color:#e1ebf3;font:16px/1.6 system-ui,sans-serif}
main{max-width:1360px;margin:auto;padding:3vw}h1{line-height:1.2;margin:14px 0 8px;font-size:clamp(25px,4vw,44px)}
a,output{color:#9ae0ca}p{color:#b9cbd8}.flow,.links,.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:18px 0}
.flow b,button{background:#183447;border:1px solid #496678;border-radius:7px;padding:6px 10px;color:#ecf5fb;font:inherit}
.flow span{color:#a2dfcb}button{cursor:pointer}button:disabled{opacity:.45}output{min-width:5em}
input{flex:1;min-width:110px;accent-color:#93dbbe}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
figure{margin:0;min-width:0;background:#122635;border:1px solid #365264;border-radius:9px;overflow:hidden}
figcaption{padding:6px 12px;font-size:14px}img{display:block;width:100%;height:auto;background:#0f1c28}
@media(max-width:650px){.panels{grid-template-columns:1fr}main{padding:14px}}
</style></head><body><main>
<a href="../../../editable_abc_20261128/evaluation_ABC/index.html#s1-three-view">返回 S1 三摄回放</a>
<h1>正前视横移逐帧对照</h1>
<p>scene-065 · S1 __STEP__ · 正前视右移 1 m · raw104–143 · 10 Hz</p>
<div class="flow" role="group" aria-label="正前视视频生成组件"><b>实拍参考</b><span>＋</span><b>S1 目标机位渲染</b><span>→</span><b>ReCamDriving</b><span>→</span><b>同机位逐帧对照</b></div>
<div class="controls"><button type="button" id="prev">上一帧</button><button type="button" id="play">播放</button>
<input type="range" id="seek" min="104" max="143" value="119" step="1" aria-label="同步时刻">
<button type="button" id="next">下一帧</button><output id="clock" for="seek"></output></div>
<div class="panels">__FIGURES__</div><div class="links">__LINKS__</div>
<script>
const data=__DATA__,seek=document.querySelector('#seek'),clock=document.querySelector('#clock');
const prev=document.querySelector('#prev'),next=document.querySelector('#next'),play=document.querySelector('#play');
const items=Array.from(document.querySelectorAll('.panels img'));let timer=0,revision=0;
function stop(){clearTimeout(timer);timer=0;play.textContent='播放';}
async function draw(raw){
  const id=++revision;
  raw=Math.min(data.stop,Math.max(data.start,raw));
  seek.value=raw;prev.disabled=raw===data.start;next.disabled=raw===data.stop;
  const srcs=Object.values(data.paths).map(path=>'video_media/'+path.replace('{raw}',raw));
  try{
    await Promise.all(srcs.map(src=>{const i=new Image();i.src=src;return i.decode();}));
    if(id!==revision)return;
    items.forEach((img,i)=>img.src=srcs[i]);
    clock.value='raw'+raw;
    clock.dataset.raw=raw;
  }catch(err){if(id===revision){stop();clock.value='帧读取失败';}}
}
function advance(){const raw=Number(seek.value);
  if(raw===data.stop){stop();return;}
  timer=setTimeout(async()=>{await draw(raw+1);if(timer)advance();},100);
}
seek.oninput=()=>{stop();draw(Number(seek.value));};
prev.onclick=()=>{stop();draw(Number(seek.value)-1);};next.onclick=()=>{stop();draw(Number(seek.value)+1);};
play.onclick=async()=>{if(timer){stop();return;}if(Number(seek.value)===data.stop)await draw(data.start);
  play.textContent='暂停';advance();};
draw(Number(seek.value));
</script></main></body></html>"""
    page = page.replace("__STEP__",str(selected["step"]//1000)+"K").replace("__FIGURES__",figures)
    page = page.replace("__LINKS__",links).replace("__DATA__",payload)
    write(PAGE,page.encode("utf-8"))
    return len(paths)


def check(panels):
    from playwright.sync_api import sync_playwright
    chrome=Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(chrome) if chrome.is_file() else None)
        errors=[]
        for width in (1440,375):
            tab=browser.new_page(viewport={"width":width,"height":850})
            tab.on("pageerror",lambda e:errors.append(str(e)))
            tab.goto(PAGE.as_uri(),wait_until="domcontentloaded")
            assert tab.locator(".panels img").count()==panels
            for raw in range(RAW_START, RAW_STOP+1):
                tab.locator("#seek").evaluate("(e,n)=>{ e.value=n; e.dispatchEvent(new Event('input')); }",raw)
                tab.wait_for_function("n=>document.querySelector('#clock').dataset.raw===String(n)",arg=raw)
                frames=tab.locator(".panels img").evaluate_all("async imgs=>{await Promise.all(imgs.map(i=>i.decode()));return imgs.map(i=>[i.src,i.naturalWidth,i.naturalHeight]);}")
                assert all(f"raw{raw:03}" in src and (w,h)==(832,480) for src,w,h in frames)
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
            tab.close()
        browser.close()
        assert not errors
    emit(DEST/"video_browser.json",dict(camera="front",panel_count=panels,widths=[1440,375],frames_per_width=40))


def link_report():
    from deliver import ABC
    abc = ABC / "index.html"
    html=abc.read_text(encoding="utf8")
    marker='<a id="s1-video-review"'
    if marker in html:
        return
    ndx=html.index('<div class="tri-flow"')
    link='<p><a id="s1-video-review" href="../../research/S1_front3_vehicle_box_only_20261210/continuation/video_review.html">正前视右移 1 m · ReCamDriving 逐帧对照</a></p>'
    write(abc,(html[:ndx]+link+html[ndx:]).encode("utf8"))


if __name__ == "__main__":
    if all((DEST / name).is_file() for name in ("video_delete_a9_qwen_delivery.json", "video_assessment.json",
                                                "video_metrics.json", "video_frames.json")):
        build_final()
        from video_browser import check_final
        check_final()
    else:
        check(build())
    link_report()
    print(PAGE,flush=True)
