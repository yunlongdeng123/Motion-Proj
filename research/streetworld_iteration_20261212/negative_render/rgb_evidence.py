"""Render a small side-by-side diagnostic directly from verified frame exports."""
from capture_negative import *


def main():
    groups=[]
    body=[]
    for j,frame in ((0,39),(1,58)):
        prefix=f"anchor113_{j:02d}"
        folder=OUT/"recognition"/prefix
        receipt=read(OUT/f"{prefix}.json")
        assert sha(folder/"rows.json")==receipt["audit_sha"]["rows.json"]
        samples=read(folder/"rows.json")
        assert receipt["rgb_match"]==80 and receipt["changed_triplets"]==50
        assert receipt["negative_pixels"]==0
        duplicates={k:sum(sum(d["near"] and d["track"]=="A3" for d in r["positive"][k]["right"])>1
                          for r in samples) for k in ("confirm","texture","visibility")}
        groups.append(dict(j=j,duplicates=duplicates,visible_pixels=receipt["right_pixel_range"],
           late_visible_pixels=receipt["late_pixel_range"],counts={g:{m:{k:v for k,v in receipt[g][m].items()
              if not k.endswith("_t")} for m in ("confirm","texture","visibility")}
              for g in ("positive","positive_late","single","sustained")}))
        a,b=np.hsplit(cv2.imread(str(folder/f"{frame:02d}.jpg")),2)
        row=samples[frame]
        old=row["single"]["confirm"]
        new=row["single"]["visibility"]
        pre=row["positive"]["visibility"]
        assert old["flags"]["near"] and not new["flags"]["near"]
        event=next(e for e in new["diagnostics"] if e["cam"]==2)
        datum=event["data"]
        strip=[]
        for camera,side,title,col in ((a,pre,"Present",(130,220,78)),(b,old,"Removed | previous tracker",(100,110,255)),
                       (b,new,"Removed | RGB blocks",(255,195,80))):
            image=camera.copy()
            for d in side["right"]:
                if d["near"]:
                    x,y,r,e=np.rint(d["xyxy"]).astype(int)
                    cv2.rectangle(image,(x,y),(min(r,415),min(e,239)),col,2,cv2.LINE_AA)
            banner=np.full((30,W,3),[24,20,16],"uint8")
            cv2.putText(banner,title,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.53,(238,223,194),1,cv2.LINE_AA)
            strip.append(np.vstack([banner,image[76:]]))
        label=np.full((27,3*W,3),[41,32,23],"uint8")
        cv2.putText(label,f"Seed 113   Episode {j}   Step {frame}   |   Changed blocks {datum['changed']:.1%}   |   Longest changed run {datum['longest']}",
                    (8,19),cv2.FONT_HERSHEY_SIMPLEX,.51,(226,218,171),1,cv2.LINE_AA)
        body.extend([label,np.hstack(strip)])
    sheet=np.vstack(body)
    assert cv2.imwrite(str(OUT/"recognition.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,94])
    receipts={f:read(OUT/f"{f}.json") for f in ("development","extension","final_dev","additional")}
    assert all(receipts[q]["frozen_sha"]==sha(OUT/"recognition_lock.json") for q in ("final_dev","additional"))
    assert all(sha(OUT/f"recognition/{q}/scores.json")==receipts[q]["series_sha"] for q in ("final_dev","additional"))
    write(OUT/"recognition.json",dict(anchor=groups,image_sha=sha(OUT/"recognition.jpg"),
          plans={k:v["results"] for k,v in receipts.items()},frozen_sha=sha(OUT/"recognition_lock.json")))


if __name__=="__main__":
    main()
