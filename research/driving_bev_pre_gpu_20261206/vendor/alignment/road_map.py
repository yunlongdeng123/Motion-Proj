"""Lane polygons from actual boundary geometry, with explicit unknown-width regions."""
import numpy as np
from shapely.geometry import Polygon,Point,LineString
from shapely.ops import unary_union
def corridors(features,lanes):
    lines={};byid={str(l['id']):l for l in lanes}
    for f in features:
        kind=next(k for k in f if k!='id');p=f[kind].get('polyline')
        if p and len(p)>1:lines[str(f['id'])]=LineString([(v.get('x',0),v.get('y',0)) for v in p])
    known=[];fallback=[]
    for lane in lanes:
        x=lane['xyz'][:,:2];left=[];right=[];valid=[]
        for j,p in enumerate(x):
            direction=x[min(j+1,len(x)-1)]-x[max(j-1,0)];direction/=max(1e-8,np.linalg.norm(direction));normal=np.array([-direction[1],direction[0]]);points=[];flags=[]
            for side,sign in [('left',1),('right',-1)]:
                found=None
                for spec in lane['spec'].get(side+'_boundaries',[]):
                    line=lines.get(str(spec['boundary_feature_id']))
                    if line is not None and spec.get('lane_start_index',0)<=j<=spec.get('lane_end_index',len(x)):
                        q=np.array(line.interpolate(line.project(Point(p))).coords[0]);width=sign*(q-p)@normal
                        if .5<width<6:found=q;break
                if found is None:
                    for neighbor in lane['spec'].get(side+'_neighbors',[]):
                        other=byid.get(str(neighbor['feature_id']))
                        if other is not None and neighbor.get('self_start_index',0)<=j<=neighbor.get('self_end_index',len(x)):
                            q=np.array(other['line'].interpolate(other['line'].project(Point(p))).coords[0]);width=sign*(q-p)@normal/2
                            if .7<width<5:found=p+sign*width*normal;break
                flags.append(found is not None);points.append(p+sign*1.8*normal if found is None else found)
            left.append(points[0]);right.append(points[1]);valid.append(all(flags))
        for j in range(len(x)-1):
            shape=Polygon([left[j],left[j+1],right[j+1],right[j]]).buffer(0)
            if shape.area>0:(known if valid[j] and valid[j+1] else fallback).append(shape)
    return unary_union(known),unary_union(known+fallback)
