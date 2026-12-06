"""Metric BEV and camera projections from actual UniAD tracking box corners."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image

from driving_lab.common import OUT,RAW,read
from driving_lab.dynamics import box_corners


def main():
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':9,'figure.facecolor':'#101720',
        'axes.facecolor':'#182432','axes.edgecolor':'#65758a','axes.labelcolor':'#d9e4f3','xtick.color':'#a8bacd',
        'ytick.color':'#a8bacd','text.color':'#dfe9f5','legend.facecolor':'#243245','legend.edgecolor':'#4a5d74'})
    case=read(OUT/'cases/capture_multiview_uniad_reactive_native.json')
    episode=read(RAW/'closed_loop/formal_r1/multiview/uniad/reactive/native/episode.json')
    maps=json.loads((OUT/'maps.js').read_text(encoding='utf-8').split('=',1)[1].rstrip(';'))
    world=next(m for m in maps if m['id']=='waymo065');origin=np.array(world['source_origin_world']);a=world['source_world_yaw_rad']
    R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    fig,axes=plt.subplots(2,2,figsize=(15,10),constrained_layout=True)
    edges=[(0,1),(1,5),(5,4),(4,0),(3,2),(2,6),(6,7),(7,3),(0,3),(1,2),(5,6),(4,7)]
    for col,index in enumerate([0,len(case['decisions'])-1]):
        d=case['decisions'][index];f=next(f for f in case['frames'] if abs(f['t']-d['t'])<1e-6)
        ax=axes[0,col];ego=np.array(f['ego'][:2])
        for feature in world['features']:
            if feature['kind'] in ['road_edge','road_line']:
                pts=np.array(feature['points']);ax.plot(pts[:,0],pts[:,1],color='#9aaaba',lw=.7,alpha=.6)
        for obj in f['objects']:
            actor=case['actors'][obj[0]];x,y,yaw=obj[1:4];L,W=actor['dimensions'][:2]
            local=np.array([[L/2,W/2],[L/2,-W/2],[-L/2,-W/2],[-L/2,W/2]])
            rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            ax.add_patch(Polygon(local@rot.T+[x,y],facecolor='#577c9b55',edgecolor='#789bb9',lw=1))
        ax.add_patch(Polygon(f['ego_corners'],facecolor='#3b977455',edgecolor='#70dda8',lw=1.3,label='实际车辆框'))
        shown=0
        for box in d['perception']['boxes']:
            if box['score']<.3:continue
            pts=(np.array(box['footprint_world'])-origin[:2])@R
            ax.add_patch(Polygon(pts,fill=False,edgecolor='#d992e5',lw=1.2,ls='--',label='UniAD 跟踪框' if shown==0 else None));shown+=1
        for name,color in [('plan','#f2c85c'),('actual_future','#c59eff')]:
            points=np.array([d['origin']]+d[name]);ax.plot(points[:,0],points[:,1],'-o',lw=1.6,ms=2,color=color,label='模型计划' if name=='plan' else '同刻后续实际')
        ax.set(xlim=(ego[0]-8,ego[0]+43),ylim=(ego[1]-10,ego[1]+10),xlabel='前向 x / m',ylabel='左向 y / m',title=f't={d["t"]:.2f}s · 置信度≥0.3，{shown}个跟踪框')
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2)
        ax=axes[1,col];image=Image.open(OUT/d['camera']['CAM_FRONT']);ax.imshow(image)
        cam=episode['warmup'][0]['input_info']['cam_params']['CAM_FRONT'];intr=cam['intrinsic'];w,h=intr['W'],intr['H']
        K=np.array([[w/(2*np.tan(intr['fovx']/2)),0,intr['cx']],[0,h/(2*np.tan(intr['fovy']/2)),intr['cy']],[0,0,1.]])
        C=np.array(cam['l2c'])
        world_to_lidar=np.linalg.inv(np.array(d['perception']['world_transform']))
        for obj in episode['rows'][index]['objects']:
            corners=box_corners(dict(obj,pose=np.array(obj['pose'])))
            lid=corners@world_to_lidar[:3,:3].T+world_to_lidar[:3,3]
            p=lid@C[:3,:3].T+C[:3,3];uv=p@K.T;uv=uv[:,:2]/uv[:,2:]
            for u,v in edges:
                if min(p[u,2],p[v,2])>.1:ax.plot(uv[[u,v],0],uv[[u,v],1],color='#80b8e8',lw=.65,alpha=.8)
        for box in d['perception']['boxes']:
            if box['score']<.3:continue
            p=np.array(box['corners_model_lidar'])@C[:3,:3].T+C[:3,3];uv=p@K.T;uv=uv[:,:2]/uv[:,2:]
            for u,v in edges:
                if min(p[u,2],p[v,2])>.1:ax.plot(uv[[u,v],0],uv[[u,v],1],color='#f289e6',lw=.9)
        ax.set(xlim=(0,w),ylim=(h,0),title='原前视输入 · 蓝色：标注框 · 紫色：UniAD 跟踪框');ax.axis('off')
    fig.suptitle('UniAD 真实 GPU 识别采集 · 原闭环运动保持不变 · 规划最大差 0',fontsize=15)
    fig.savefig(OUT/'perception_preview.png',dpi=160);plt.close(fig)
    print(OUT/'perception_preview.png')


if __name__=='__main__':main()
