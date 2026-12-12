"""Recompute light receipts and plots with local NumPy 1.26. No model, GPU or scene files."""
import hashlib
from html import escape
import json
from pathlib import Path
import math
import numpy as np

BASE=Path(__file__).resolve().parent
TITLES={"real":"纯真实","both":"原混合","tail450":"课程"}
COLORS={"real":"#83b3ff","both":"#f5b477","tail450":"#6cdfbc"}
BG="#0d151e"
EDGE="#364556"
GRAY="#9cafc1"
TEXT="#eef4fb"
read=lambda n:json.loads((BASE/n).read_text(encoding="utf-8"))
sha=lambda n:hashlib.sha256((BASE/n).read_bytes()).hexdigest()


def put(name,data):
    (BASE/name).write_bytes(data.encode("utf-8"))


def save(name,obj):
    put(name,json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+"\n")


class Canvas:
    def __init__(self,w,h,label):
        self.w,self.h=w,h
        self.items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{escape(label)}</title>',
              '<style>text{font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
        self.box(0,0,w,h,BG,BG,0)

    def box(self,x,y,w,h,fill="#162431",stroke=EDGE,r=10):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}"/>')

    def text(self,x,y,text,size=18,color=TEXT,align="start",bold=False):
        weight=650 if bold else 400
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{escape(str(text))}</text>')

    def line(self,x,y,u,v,c=EDGE,width=1):
        self.items.append(f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{c}" stroke-width="{width}" stroke-linecap="round"/>')

    def arrow(self,d,x,y):
        self.items.append(f'<path d="{d}" fill="none" stroke="#90a7bd" stroke-width="2"/>')
        self.items.append(f'<path d="M{x} {y} l-10 -5 v10 Z" fill="#90a7bd"/>')

    def dot(self,x,y,c,r=5):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def finish(self,name):
        put(name,"\n".join(self.items+["</svg>",""]))


def architecture():
    c=Canvas(1120,267,"训练与验证数据流")
    c.text(26,35,"固定训练预算，改变样本顺序",22,TEXT,bold=True)
    def component(x,y,w,title,sub,color=TEXT):
        c.box(x,y,w,78)
        c.text(x+w/2,y+30,title,19,color,"middle",True)
        c.text(x+w/2,y+57,sub,15,GRAY,"middle")
    component(25,60,181,"仿真 960 个锚点","规划与恢复各 480",COLORS["both"])
    component(25,165,181,"真实 960 个锚点","OpenScene 日志",COLORS["real"])
    component(254,112,220,"先仿真，再真实","450 步 + 450 步",COLORS["tail450"])
    component(526,112,207,"自车轨迹规划器","4 个状态 → 8 个轨迹点")
    component(795,60,300,"轨迹平均位移误差","真实与仿真录制分别计算")
    component(795,165,300,"两阶段驾驶评分","34 组 · 844 个场景 · 3 个种子")
    c.arrow("M206 99 H228 V139 H249",253,139)
    c.arrow("M206 204 H228 V164 H249",253,164)
    c.arrow("M474 151 H521",525,151)
    c.arrow("M733 141 H760 V99 H790",794,99)
    c.arrow("M733 163 H760 V204 H790",794,204)
    c.finish("architecture.svg")


def plot_development(dev):
    index=[0,90,150,225,300,450]
    items=dev["selection"]["development"]
    c=Canvas(1120,403,"延长末段真实训练对真实误差和仿真误差的影响")
    c.text(26,37,"各用 900 步，真实与仿真开发误差向相反方向变化",22,TEXT,bold=True)
    for j,(title,ymin,ymax,keys,ticks) in enumerate((
            ("真实开发集",.6,.9,["mini"],[.6,.7,.8,.9]),
            ("仿真开发集",2.5,3.7,["pdm","recovery"],[2.5,2.9,3.3,3.7]))):
        x0=83+548*j
        xx=lambda n:x0+430*n/450
        yy=lambda y:307-191*(y-ymin)/(ymax-ymin)
        c.text(x0,83,title+" · ADE（米，越低越好）",17,TEXT,bold=True)
        for tick in ticks:
            y=yy(tick)
            c.line(x0,y,x0+430,y)
            c.text(x0-12,y+5,f"{tick:.1f}",15,GRAY,"end")
        for n in index:
            c.text(xx(n),333,str(n),15,GRAY,"middle")
        c.text(x0+215,372,"末段纯真实更新数",16,GRAY,"middle")
        for k,key in enumerate(keys):
            col=dict(mini=COLORS["tail450"],pdm=COLORS["both"],recovery=COLORS["real"])[key]
            points=[(xx(t),yy(items[f"tail{t}"]["log_ade"][key])) for t in index]
            for left,right in zip(points,points[1:]):c.line(*left,*right,col,3)
            for px,py in points:c.dot(px,py,col,4)
            if j==0:
                for n,(px,py) in zip(index,points):
                    c.text(px,py-12,f'{items[f"tail{n}"]["log_ade"][key]:.3f}',15,col,"middle")
            else:
                c.line(x0+301+k*78,78,x0+319+k*78,78,col,3)
                c.text(x0+326+k*78,83,"规划" if k==0 else "恢复",14,col)
    c.finish("development.svg")


def light_audit():
    stats=read("audit.json")
    assert stats["session_sha"]==sha("sessions.json") and stats["choice"]=="tail450"
    raw=read("sessions.json")
    sessions={k:set(v["real"][0]["by_session"]) for k,v in raw.items()}
    assert len(sessions["audit_real"])==8 and len(sessions["extra_real"])==9
    assert sessions["audit_real"]==sessions["audit_pdm"]==sessions["audit_recovery"]
    assert not sessions["extra_real"].intersection(sessions["audit_real"])
    compact={}
    for domain,tables in raw.items():
        ids=sorted(tables["real"][0]["by_session"])
        n=len(ids)
        ix=np.random.default_rng(41731).integers(0,n,(10000,n))
        vectors={}
        for arm,records in tables.items():
            assert len(records)==3 and all(set(r["by_session"])==set(ids) for r in records)
            x=np.array([[r["by_session"][k] for k in ids] for r in records])
            vectors[arm]=x.mean(axis=0)
            assert abs(x.mean()-stats["results"][domain][arm]["recording_ade"])<1.e-10
        compact[domain]=summaries(vectors,ix)
        for key,arm,other in (("both_minus_real","both","real"),("tail450_minus_both","tail450","both"),
                               ("tail450_minus_real","tail450","real")):
            previous=stats["results"][domain][arm]["minus_"+other]
            np.testing.assert_allclose(compact[domain][key]["interval95"],previous["recording_interval95"],atol=1.e-12,rtol=0)
    return compact


def check_provenance(paired,src):
    def archive_sha(obj):
        raw=json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n"
        return hashlib.sha256(raw.encode()).hexdigest()
    method=read("method.json")
    dev=read("development.json")
    audit=read("audit.json")
    selected=dev["selection"]
    assert selected["method_sha"]==sha("method.json")
    assert method["seeds"]==selected["seeds"]==paired["seeds"]==src["seed_order"]==[41,157,419]
    for file in ("cpu.sh","curriculum.py"):assert sha(file)==method["source"][file]
    assert sha("audit.py")==audit["script_sha"]
    assert sha("paired.py")==paired["calculation_sha"]
    profile=read("profile.json")
    assert sha("diagnose.py")==profile["sha"]
    assert profile["source_exposure_verified"] and profile["baseline_individual_anchor_order_verified"]
    assert len(dev["rows"])==18
    for row in dev["rows"]:
        prof=next(p for p in profile["models"][row["arm"]]["logs"] if p["seed"]==row["seed"])
        assert prof["checkpoint"]==row["checkpoint_sha"] and prof["after"]==row["dev_log_ade"]
        assert [prof[s] for s in ("real","pdm","recovery")]==row["source_exposures"]==[28800,14400,14400]
        assert row["model_sha"]==selected["fingerprints"][f'{row["arm"]}_{row["seed"]}']
        assert row["finite"] and row["recovered"] and row["steps"]==900
    contract=paired["screen_contract"]
    done=read("screen_done.json")
    assert archive_sha(contract)==done["contract"] and sha("screen_done.json")==paired["screen_receipt_sha"]
    assert contract["worker_sha"]==sha("screen.py") and contract["audit_sha"]==sha("audit.json")
    assert contract["selection_sha"]==audit["selection_sha"]==archive_sha(selected)
    assert contract["gate_sha"]==method["source"]["completed.json"]
    assert contract["native_sha"]==method["source"]["native.py"]
    assert [d["group"] for d in src["measurements"]]==contract["groups"]
    assert done["scored"]==paired["actual_new_evaluations"]==2532
    assert paired["maximum_component_error"]<1.e-10 and paired["all_histories_match"]


def summaries(arrays,ix):
    vectors=dict(arrays)
    vectors.update({f"{a}_minus_{b}":arrays[a]-arrays[b] for a,b in
             (("both","real"),("tail450","both"),("tail450","real"))})
    return {k:dict(point=float(x.mean()),n=len(x),interval95=np.percentile(x[ix].mean(axis=1),[2.5,97.5]).tolist())
            for k,x in vectors.items()}


def light_native():
    src=read("maps.json")
    paired=read("paired.json")
    check_provenance(paired,src)
    assert sha("maps.json")==paired["paired_sha"] and paired["groups"]==paired["recordings"]==34
    groups=sorted(src["measurements"],key=lambda r:r["recording"])
    assert len({g["recording"] for g in groups})==34 and sum(g["n"] for g in groups)==844
    indices=np.random.default_rng(41731).integers(0,34,(10000,34))
    assert hashlib.sha256(indices.tobytes()).hexdigest()==paired["resampling"]["bootstrap_indices_sha"]
    vectors={k:np.array([d["score"][k] for d in groups]).mean(axis=1) for k in TITLES}
    compact=summaries(vectors,indices)
    for key,values in compact.items():
        old=paired["summary"]["combined"][key[8:] if key.startswith("tail450_") else key]
        score=old["mean" if "mean" in old else "diff"]["score"]
        assert abs(values["point"]-score)<1.e-10
        np.testing.assert_allclose(values["interval95"],old["interval95"],atol=1.e-12,rtol=0)
    return compact


def chart(native):
    c=Canvas(1120,433,"已观察的 34 组诊断子集，三法 EPDMS 及两两差值")
    c.text(28,36,"两阶段驾驶评分 · 已观察的 34 组诊断子集",22,TEXT,bold=True)
    c.text(28,68,"每次录制整体抽样，保留全部 3 个种子。横线为 95% 配对自举区间。",16,GRAY)
    for panel,keys in enumerate((list(TITLES),["both_minus_real","tail450_minus_real","tail450_minus_both"])):
        x0=29+550*panel
        c.box(x0,91,514,317)
        c.text(x0+19,123,"分数（百分制，越高越好）" if panel==0 else "分差（百分点，正数表示前者更高）",17,TEXT,bold=True)
        magnitude=max(max(abs(v)*100 for v in native[k]["interval95"]) for k in keys)
        cap=math.ceil(magnitude/2)*2
        zero=x0+255 if panel else x0+24
        scale=(226 if panel else 463)/cap
        for frac in ([-1,0,1] if panel else [0,.5,1]):
            x=zero+frac*scale*cap
            c.line(x,146,x,364,"#6b8296" if panel and not frac else EDGE,1)
            c.text(x,387,f"{frac*cap:g}",14,GRAY,"middle")
        for k,key in enumerate(keys):
            y=193+k*78
            value=native[key]
            lo,hi=[z*100 for z in value["interval95"]]
            point=value["point"]*100
            a=key.split("_minus_")
            color=COLORS[a[0]]
            c.text(x0+22,y-22," − ".join(TITLES[q] for q in a),17,color,bold=True)
            c.text(x0+484,y-22,f"{point:.2f}   [{lo:.2f}, {hi:.2f}]",16,TEXT,"end")
            c.line(zero+lo*scale,y,zero+hi*scale,y,color,3)
            for num in (lo,hi):c.line(zero+num*scale,y-6,zero+num*scale,y+6,color,2)
            c.dot(zero+point*scale,y,color,6)
    c.finish("paired.svg")


if __name__=="__main__":
    architecture()
    plot_development(read("development.json"))
    aud=light_audit()
    if (BASE/"paired.json").exists():
        nav=light_native()
        chart(nav)
        save("intervals.json",dict(audit=aud,screen=nav,bootstrap_repetitions=10000,seed=41731))
        for k,v in nav.items():print(k,round(v["point"]*100,3),np.round(np.array(v["interval95"])*100,3))
        print("ALL_RECEIPTS_VERIFIED")
    else:print("REAL_AND_SIMULATED_AUDITS_VERIFIED")
