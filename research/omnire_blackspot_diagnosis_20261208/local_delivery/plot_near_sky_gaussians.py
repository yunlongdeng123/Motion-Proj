"""Interactive3D saved near-sky Gaussian centers and true scale axes."""
from pathlib import Path
import json,numpy as np,plotly.graph_objects as go
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208')
OUT=BASE/'audit20k/near_sky_geometry';n=np.load(OUT/'near_sky_candidates.npz')
packet=next(p for p in json.loads((BASE.parent/'OmniRe_scene065_pre_gpu_20261208/query_packets.json').read_text())['packets'] if p['raw']==119 and p['case']=='yaw+0')
T=np.linalg.inv(np.array(packet['cameras'][0]['T_omnire_from_camera']));K=np.array(packet['cameras'][0]['K'])
p=n['centers_camera'];opacity=n['opacity'].ravel();q=n['quats_wxyz'];q=q/np.linalg.norm(q,axis=1,keepdims=True);w,x,y,z=q.T
R=np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)
R=T[None,:3,:3]@R
fig=go.Figure(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',name='近场天空背景候选',
 marker=dict(size=3,color=opacity,colorscale='OrRd',cmin=0,cmax=.6,opacity=.8,colorbar=dict(title='不透明度')),customdata=n['original_gaussian_indices'],hovertemplate='索引%{customdata}<br>右x=%{x:.2f}m<br>下y=%{y:.2f}m<br>前z=%{z:.2f}m<extra></extra>'))
selection=np.argsort(opacity*n['projected_sigma_px'][:,1]*n['projected_sigma_px'][:,0])[::-1][:64]
for axis,(color,label) in enumerate([('#fca5a5','尺度轴1'),('#86efac','尺度轴2'),('#93c5fd','尺度轴3')]):
 lines=[]
 for i in selection:
  d=R[i,:,axis]*n['sigma_xyz'][i,axis];lines.extend([p[i]-d,p[i]+d,[None,None,None]])
 a=np.array(lines,dtype=object);fig.add_trace(go.Scatter3d(x=a[:,0],y=a[:,1],z=a[:,2],mode='lines',line=dict(color=color,width=3),name=label,hoverinfo='skip'))
fig.add_trace(go.Scatter3d(x=[0],y=[0],z=[0],mode='markers+text',text=['相机'],marker=dict(size=7,color='#8ce0bb'),name='相机原点'))
corners=np.array([[0,0],[480,0],[480,320],[0,320]],dtype='float64');corners=(corners-[K[0,2],K[1,2]])/[K[0,0],K[1,1]];rays=np.c_[corners,np.ones(4)]*5
for v in rays:
 fig.add_trace(go.Scatter3d(x=[0,v[0]],y=[0,v[1]],z=[0,v[2]],mode='lines',line=dict(color='#6b879e',width=1),showlegend=False,hoverinfo='skip'))
fig.update_layout(template='plotly_dark',paper_bgcolor='#0b141e',plot_bgcolor='#0b141e',title='5K · raw119 · 天空前的近场背景高斯',margin=dict(l=0,r=0,t=55,b=0),
 scene=dict(xaxis_title='右 x / m',yaxis_title='下 y / m',zaxis_title='前 z / m',aspectmode='data',camera=dict(eye=dict(x=1.4,y=-1.1,z=.8))))
html=fig.to_html(full_html=True,include_plotlyjs=True,config={'responsive':True})
html=html.replace('<body>','<body style="margin:0;background:#0b141e;color:#c7d4e1;font:14px sans-serif">').replace('</body>','<p style="padding:0 18px">1769个中心位于实拍天空角域、距相机10m内的背景候选；64个高权重面积候选展示1σ尺度轴。拖动旋转，滚轮缩放。</p><p style="padding:0 18px">免责声明：此图显示候选中心与协方差，逐核可见贡献未单独渲染。</p></body>')
(OUT/'gaussians_3d.html').write_text(html,encoding='utf-8');print('NEAR_SKY_3D_POINTS',len(p))
