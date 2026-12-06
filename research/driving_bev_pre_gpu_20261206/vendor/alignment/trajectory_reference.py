"""Explicit planning-reference conversion; original network outputs stay available."""
import numpy as np
def lidar_to_rear(points,offset,headings=None):
    p=np.asarray(points,dtype='float64');d=np.asarray(offset,dtype='float64')[:2]
    if headings is None:
        increments=np.diff(np.vstack((np.zeros((1,2)),p)),axis=0);angles=np.arctan2(increments[:,1],increments[:,0]);headings=[];previous=0.
        for pos,inc,a in zip(p,increments,angles):
            if np.linalg.norm(inc)>.2 and pos[0]>=-.05:previous+=float(np.clip(np.arctan2(np.sin(a-previous),np.cos(a-previous)),-.5,.5))
            headings.append(previous)
    headings=np.asarray(headings);c,s=np.cos(headings),np.sin(headings);future_offset=np.column_stack((c*d[0]-s*d[1],s*d[0]+c*d[1]));return p+d-future_offset,headings
def rear_to_center(points,headings,offset_x=1.458):
    p=np.asarray(points);return p+np.column_stack((np.cos(headings),np.sin(headings)))*offset_x
