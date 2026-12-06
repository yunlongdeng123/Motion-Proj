"""Scientific plot of recorded native motion, exact box dimensions and contact witnesses."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

ROOT=Path(__file__).resolve().parent


def polygon(pose,dim):
    x,y,a=pose;c,s=np.cos(a),np.sin(a);l,w=dim[:2]
    return np.array([[l/2,w/2],[l/2,-w/2],[-l/2,-w/2],[-l/2,w/2]])@np.array([[c,s],[-s,c]])+[x,y]


def main():
    data=ROOT/'viewer_data';catalog=json.loads((data/'catalog.json').read_text(encoding='utf-8-sig'));maps={m['id']:m for m in json.loads((data/'maps.json').read_text(encoding='utf-8-sig'))}
    plt.rcParams.update({'figure.facecolor':'#101720','axes.facecolor':'#101923','text.color':'#e0e8f3','axes.labelcolor':'#e0e8f3','xtick.color':'#abbfd3','ytick.color':'#abbfd3','axes.edgecolor':'#536b82','font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for row,control in enumerate(['official','tangent_heading']):
        for column,renderer in enumerate(['hugsim','s1']):
            title=('坐标修正诊断 / ' if control!='official' else '')+'UniAD / scene-065 / '+renderer.upper()+' / native'
            entry=next(c for c in catalog if c['title']==title and c['kind'] in ['hugsim_scene065_bridge','hugsim_control_diagnostic'])
            c=json.loads((data/'cases'/(entry['id']+'.json')).read_text(encoding='utf-8-sig'));ax=axes[row,column];xy=np.asarray([f['ego'][:2] for f in c['frames']]);f=c['frames'][-1]
            for feature in maps[c['map_id']]['features']:
                points=np.asarray(feature['points']);kind=feature['kind']
                if kind not in ['road_edge','road_line','lane']:continue
                ax.plot(points[:,0],points[:,1],color='#8c9dab' if kind=='road_edge' else '#766d51' if kind=='road_line' else '#34495e',lw=1 if kind=='road_edge' else .6,alpha=.7)
            ax.plot(xy[:,0],xy[:,1],color='#70dda8',lw=2.3,label='Executed')
            plan=np.asarray(c['decisions'][0]['plan']);ax.plot(plan[:,0],plan[:,1],'--',color='#f2c85c',lw=1.8,label='First control reference')
            for o in f['objects']:
                actor=c['actors'][o[0]]
                if np.linalg.norm(np.asarray(o[1:3])-xy[-1])>40:continue
                color='#dbb088' if actor['name'] in ['A9','A20'] else '#617c98'
                ax.add_patch(Polygon(polygon(o[1:4],actor['dimensions']),fill=False,edgecolor=color,lw=1.1))
                label=actor['name'] if actor['name'].isascii() else actor.get('native_id',actor['id'])
                ax.text(o[1],o[2]+1,label,fontsize=7,color=color,clip_on=True)
            ax.add_patch(Polygon(polygon(f['ego'][:3],c['ego_geometry']['dimensions']),facecolor='#327d61',edgecolor='#c1f2dd',alpha=.8))
            if c['contacts']:
                e=c['contacts'][-1];points=np.asarray(e['static_points'])
                if points.size:ax.scatter(points[:,0],points[:,1],s=6,c='#ff7a78',alpha=.65,label='Contact points')
                for box in e.get('dynamic_boxes',[]):ax.add_patch(Polygon(box['corners'],fill=False,edgecolor='#ff7a78',lw=2))
            ax.set_xlim(xy[0,0]-5,xy[0,0]+38);ax.set_ylim(xy[0,1]-11,xy[0,1]+12);ax.set_aspect('equal',adjustable='box');ax.grid(color='#2a394a',alpha=.5)
            ax.set_title(renderer.upper()+' | '+('Official controller' if control=='official' else 'Heading diagnostic')+' | '+str(round(c['metrics']['duration_s'],2))+' s')
            ax.set_xlabel('Forward world axis (m)');ax.set_ylabel('Left world axis (m)');ax.legend(loc='upper right',fontsize=8,facecolor='#192331',edgecolor='#536b82',labelcolor='#e0e8f3')
    fig.savefig(data/'trajectory_comparison.png',dpi=160);plt.close(fig)
    print('TRAJECTORY_FIGURE_SAVED',flush=True)


if __name__=='__main__':main()
