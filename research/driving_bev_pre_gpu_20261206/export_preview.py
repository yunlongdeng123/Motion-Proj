"""Scientific static export of the same metric data used by the replay UI."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib import font_manager
import numpy as np

from driving_lab.common import OUT, read


def main():
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False, 'font.size':10, 'figure.facecolor':'#101720',
        'axes.facecolor':'#182432', 'axes.edgecolor':'#65758a', 'axes.labelcolor':'#d9e4f3',
        'xtick.color':'#a8bacd', 'ytick.color':'#a8bacd', 'text.color':'#dfe9f5',
        'grid.color':'#354559', 'legend.facecolor':'#243245', 'legend.edgecolor':'#4a5d74'})
    def case(name): return read(OUT/'cases'/(name+'.json'))
    maps = json.loads((OUT/'maps.js').read_text(encoding='utf-8').split('=',1)[1].rstrip(';'))
    waymo = next(v for v in maps if v['id']=='waymo065')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    a = axes[0,0]
    c = case('multiview_uniad_reactive_native')
    for f in waymo['features']:
        if f['kind']=='road_edge':
            p=np.array(f['points']);a.plot(p[:,0],p[:,1],color='#aab8c7',lw=.8)
    path = np.array([f['ego'][:2] for f in c['frames']])
    a.plot(path[:,0],path[:,1],color='#70dda8',lw=2.5,label='实际执行')
    for i in [0,2,5]:
        d=c['decisions'][i];p=np.array([d['origin']]+d['plan'])
        a.plot(p[:,0],p[:,1],'--o',color='#f2c85c',lw=1,ms=2,alpha=.8,label='模型计划' if i==0 else None)
    event=c['contacts'][0]
    from scipy.spatial import ConvexHull
    impact=np.array(event['ego_box']);impact=impact[ConvexHull(impact).vertices];a.add_patch(Polygon(impact,facecolor='#3b977455',edgecolor='#70dda8',lw=1.5))
    pp=np.array(event['static_points']);a.scatter(pp[:,0],pp[:,1],c='#ff7a78',s=45,label='静态接触点',zorder=6)
    a.set(xlim=(-3,34),ylim=(-7,5),xlabel='前向 x / m',ylabel='左向 y / m',title='UniAD：同一时刻计划与实际执行')
    a.set_aspect('equal',adjustable='box');a.grid(alpha=.4);a.legend(fontsize=9)
    a=axes[0,1]
    c=case('hugsim_ltf_reactive_native');e=c['contacts'][0];points=np.array(e['context_points'])
    a.scatter(points[:,0],points[:,1],s=6,c='#8492a5',label='邻近测量点')
    from scipy.spatial import ConvexHull
    ego=np.array(e['ego_box']);ego=ego[ConvexHull(ego).vertices];a.add_patch(Polygon(ego,facecolor='#3b977466',edgecolor='#70dda8',lw=2,label='自车代理框'))
    pp=np.array(e['static_points']);a.scatter(pp[:,0],pp[:,1],c='#ff7a78',s=70,label='触发接触的点',zorder=5)
    center=ego.mean(0);a.set(xlim=(center[0]-4,center[0]+4),ylim=(center[1]-3,center[1]+3),xlabel='前向 x / m',ylabel='左向 y / m',title='LTF 静态接触：1 个点，来源观测计数 2')
    a.set_aspect('equal',adjustable='box');a.grid(alpha=.4);a.legend(fontsize=9)
    a=axes[1,0]
    for name,color,style,label in [('mechanism_follow_v2_0','#8da3bb','--','周车：自车匀速'),('mechanism_follow_v2_1','#f2c85c','-','周车：自车制动')]:
        c=case(name);a.plot([f['t'] for f in c['frames']],[f['objects'][0][4] for f in c['frames']],style,color=color,label=label,lw=2)
    a.plot([f['t'] for f in c['frames']],[f['ego'][3] for f in c['frames']],color='#70dda8',label='自车制动速度',lw=2)
    a.axvline(1.5,color='#c59eff',ls=':',label='制动干预 1.50s')
    a.set(xlabel='相对时间 / s',ylabel='速度 / (m/s)',title='跟车因果配对：周车在 1.55s 开始响应');a.grid(alpha=.4);a.legend(fontsize=9)
    a=axes[1,1]
    c=case('mechanism_cutin_v2_1');b=case('mechanism_cutin_v2_0')
    for y in [-1.8,1.8,5.4]:a.axhline(y,color='#aab8c7',lw=.8)
    p=np.array([f['ego'][:2] for f in c['frames']]);a.plot(p[:,0],p[:,1],color='#70dda8',lw=2,label='自车切入')
    for obj,color,style,label in [(c,'#f2c85c','-','周车：响应切入'),(b,'#8da3bb','--','周车：未发生切入')]:
        p=np.array([f['objects'][0][1:3] for f in obj['frames']]);a.plot(p[:,0],p[:,1],style,color=color,lw=2,label=label)
    for t in [1.,3.,5.]:
        f=min(c['frames'],key=lambda f:abs(f['t']-t));poly=np.array(f['ego_corners']);a.add_patch(Polygon(poly,facecolor='#3b977455',edgecolor='#70dda8'));o=f['objects'][0];x,y,yaw=o[1:4];dim=c['actors'][0]['dimensions'];pts=np.array([[u,v] for u,v in [[dim[0]/2,dim[1]/2],[dim[0]/2,-dim[1]/2],[-dim[0]/2,-dim[1]/2],[-dim[0]/2,dim[1]/2]]]);R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]);a.add_patch(Polygon(pts@R.T+[x,y],facecolor='#f2c85c55',edgecolor='#f2c85c'));a.text(x,y-2.8,f'{t:.0f}s',fontsize=8)
    a.set(xlim=(-18,75),ylim=(-7,9),xlabel='前向 x / m',ylabel='左向 y / m',title='切入配对：方框保持真实声明尺寸，周车减速')
    a.set_aspect('equal',adjustable='box');a.grid(alpha=.4);a.legend(fontsize=9,loc='upper right')
    fig.suptitle('驾驶闭环轨迹工作台 · 归档闭环与 CPU 机制诊断',fontsize=16)
    fig.savefig(OUT/'trajectory_preview.png',dpi=170)
    plt.close(fig)
    print(OUT/'trajectory_preview.png')


if __name__=='__main__':main()
