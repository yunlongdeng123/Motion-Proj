"""Render a lightweight, equal-scale plan view from remote trajectories for review."""
import json
from pathlib import Path
import sys
import numpy as np
from waymo_open_dataset.protos import scenario_pb2


def main():
    base=Path(sys.argv[1]).resolve()
    assert Path.cwd() in base.parents
    w=Path("../wosac")
    s=scenario_pb2.Scenario.FromString((w/"reference/womd637.pb").read_bytes())
    tr=next(t for t in s.tracks if t.id==1675)
    assert all(t.valid for t in tr.states)
    log=np.asarray([[t.center_x,t.center_y] for t in tr.states])
    final=np.array([tr.states[-1].center_x,tr.states[-1].center_y,tr.states[-1].center_z])
    origin=log[10]
    access=base/"s17/womd637/access"
    original=w/"cases/s17/womd637/adaptive"
    def states(path):
        with np.load(path/"sample.npz",allow_pickle=False) as data:
            return data["states"][:,list(data["ids"]).index(tr.id),:,:3]
    raw3=states(original)
    mix3=states(access)
    raw=raw3[:,:,:2]
    mix=mix3[:,:,:2]
    chosen=np.any(mix.astype(np.float32)!=raw.astype(np.float32),axis=(1,2))
    assert chosen.sum()==16
    opening=mix[chosen]
    white="#e8f2ff"
    blue="#67c9ff"
    orange="#ffa665"
    green="#57efc6"
    muted="#abc0d7"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 812" width="1320" height="812">',
         '<title>637f 道路边界与 1675 的 8 秒轨迹</title>',
         '<desc>等比例俯视图。原模型沿车道向西，加入地图边界后的出口分支先向西再向南，靠近记录轨迹。</desc>',
         '<defs><clipPath id="crop"><rect x="36" y="120" width="904" height="586" rx="17"/></clipPath></defs>',
         '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif}</style>',
         '<rect width="1320" height="812" rx="24" fill="#0a121e"/>']
    def text(x,y,label,sz=17,color=white,weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{sz}" font-weight="{weight}">{label}</text>')
    text(36,52,"一次右转之后，车辆驶入无中心线的道路",31,white,650)
    text(36,87,"WOMD 637f    /    对象 1675    /    种子 17    /    从第 11 帧向前推演 8 秒",18,muted)
    svg.extend(['<rect x="36" y="120" width="904" height="586" rx="17" fill="#101f30"/>',
                '<rect x="956" y="120" width="328" height="586" rx="17" fill="#122235"/>',
                '<g clip-path="url(#crop)">'])
    def canvas(p):
        q=(p-origin)*[13.,-13.]+[724.,344.]
        return q
    def path(p,color,width=1.,opacity=1.,dash=""):
        q=canvas(p)
        if len(q)<2 or np.any((q.max(axis=0)<[35,119]) | (q.min(axis=0)>[940,706])):
            return
        coords=" ".join("%.1f,%.1f" % tuple(x) for x in q)
        style=f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-opacity="{opacity}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{style}/>')
    def dot(p,color,r=5):
        x,y=canvas(p)
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" stroke="#0a121e" stroke-width="2.2" fill="{color}"/>')
    for f in s.map_features:
        edge=f.HasField("road_edge")
        if not edge and not f.HasField("lane"):
            continue
        q=f.road_edge if edge else f.lane
        xy=np.asarray([[v.x,v.y] for v in q.polyline])
        if not len(xy): continue
        visible=canvas(xy)
        hit=np.flatnonzero(np.all((visible>[10,90]) & (visible<[960,750]),axis=1))
        if not len(hit): continue
        xy=xy[max(0,hit[0]-1):hit[-1]+2]
        if edge:
            path(xy,"#7f95a8",3.8,.88)
        else:
            path(xy,"#536c86",1.5,.75,"6 6")
    path(log[:11],white,5)
    for traj,color in [(raw,orange),(opening,blue)]:
        for line in traj:
            path(np.vstack((origin,line[1::2])),color,1.6,.24)
        center=np.median(traj,axis=0)
        path(np.vstack((origin,center)),color,3.3)
        dot(center[-1],color,7.2)
    path(log[10:],green,4.0,.99,"8 6")
    for p in log[20::10]:
        dot(p,green,4.2)
    dot(log[-1],green,7.2)
    dot(origin,white,6.8)
    svg.append('</g>')
    text(749,364,"起点",17)
    text(401,687,"无中心线出口",18,blue,650)
    text(58,154,"北 ↑",16,muted)
    text(58,650,"10 米",16,muted)
    svg.append('<path d="M58 660v8h130v-8" fill="none" stroke="#bdc9d7" stroke-width="2"/>')
    text(982,161,"平均三维终点误差",22,white,650)
    text(982,196,"按 32 条完整推演统计",16,muted)
    def value(y,title,v,color):
        text(982,y,title,17,color)
        text(982,y+42,f"{v:.2f} 米",32,color,650)
    def error(pred): return np.linalg.norm(pred[:,-1]-final,axis=1)
    value(248,"原车道跟随",error(raw3).mean(),orange)
    value(343,"两种路径混合",error(mix3).mean(),white)
    svg.append('<path d="M982 418H1257" stroke="#345169"/>')
    value(463,"单看出口分支的 16 条",error(mix3[chosen]).mean(),blue)
    text(982,557,"终点与记录相距 5 米以内",16,muted)
    text(982,599,f"{(error(raw3)<5).sum()} / 32   →   {(error(mix3)<5).sum()} / 32",28,white,650)
    text(982,651,"灰色实线为道路边界",16,muted)
    text(982,678,"灰色虚线为车道中心线",16,muted)
    for x,color,label in ((36,white,"历史 1 秒"),(226,orange,"车道跟随"),(432,blue,"出口分支"),(632,green,"实际记录")):
        svg.append(f'<path d="M{x} 745h34" stroke="{color}" stroke-width="4"/>')
        text(x+46,751,label,17,color)
    text(36,785,"彩色细线为单次推演，实线为逐时刻坐标中位数。实际记录只在评测和作图时读取。",16,muted)
    svg.append('</svg>')
    (base/"turn.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
