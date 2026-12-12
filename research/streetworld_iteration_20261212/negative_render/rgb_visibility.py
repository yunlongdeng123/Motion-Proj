"""Frozen visibility decision on detector proposals and optical evidence only."""
import cv2
from rgb_extra import ExtraGuard
from rgb_guard import changes


class Visibility(ExtraGuard):
    def accept(self,old,new,p,d,flow):
        if flow is not None:return super().accept(old,new,p,d,flow)
        if d["via"]!="detect" or d["score"] is None or d["score"]<.65:
            return False,dict(reason="no_flow")
        # When sparse LK fails, a large, freshly detected edge fragment can still
        # be confirmed by a rigid template match. Require strong correlation and
        # low block residuals in the visible lower strip, independently.
        x,y,r,b=map(int,p["xyxy"])
        x+=6
        y+=5
        r-=6
        b-=12
        if b-y<12 or r-x<48:return False,dict(reason="too_small")
        template=old[y:b,x:r]
        u=max(0,x-30)
        v=max(0,y-14)
        area=new[v:b+15,u:r+31]
        if min(template.shape[:2])<12 or float(template.std())<8.:
            return False,dict(reason="flat")
        similarities=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,(a,c)=cv2.minMaxLoc(similarities)
        shift=(a+u-x,c+v-y)
        match=changes(old,new,p["xyxy"],shift)
        if not match:return False,dict(reason="no_support")
        ok=score>=.70 and match["q80"]<15 and match["changed"]<.12
        return bool(ok),dict(match,recovery="template",ncc=float(score),shift=shift)
