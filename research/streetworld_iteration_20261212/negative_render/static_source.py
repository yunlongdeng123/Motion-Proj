"""CPU-only extraction of local analysis arrays. Arrays and checkpoint stay on the remote."""
from road_atlas import *
import gzip
import hashlib
from scipy.spatial.transform import Rotation

STATIC=OUT/"static_inspection.npz"


def extract():
    import torch
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(2)
    cp=Path(read(S/"extension40/selected.json")["checkpoint"])
    digest=hashlib.sha256()
    with cp.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):digest.update(chunk)
    assert digest.hexdigest()=="1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33"
    with gzip.open(cp,"rb") as f:
        obj=torch.load(f,map_location="cpu",weights_only=False)
    assert obj["step"]==35000
    s=obj["static"]
    print("fields",[(k,type(v).__name__,tuple(v.shape) if torch.is_tensor(v) else "") for k,v in enumerate(s[:9])],flush=True)
    print("row keys",list(obj["unique_rows"]["static"]),flush=True)
    norm=np.loadtxt(S/"inputs/transform_matrix.txt")
    scale=np.linalg.norm(norm[:3,0])
    data=[x.detach().numpy() for x in s[1:7]]
    xyz,dc,rest,scales,quats,opacity=data
    world=(xyz-norm[:3,3])@np.linalg.inv(norm[:3,:3]).T
    sigma=np.exp(scales)/scale
    # Keep only the region around the right branch of the road and broad kernels.
    keep=((world[:,0]>2305)&(world[:,0]<2340)&(world[:,1]>1338)&(world[:,1]<1372)&
          (world[:,2]>-25)&(world[:,2]<-12))|(sigma.max(axis=1)>.6)
    print("static",len(xyz),"local",int(keep.sum()),"degree",int(s[0]),flush=True)
    np.savez(STATIC,row=np.flatnonzero(keep),world=world[keep],degree=int(s[0]),norm=norm,
             coeffs=np.concatenate([dc[keep],rest[keep]],axis=1).transpose(0,2,1),sigma=sigma[keep],
             quats=quats[keep],opacity=1/(1+np.exp(-opacity[keep,0])))
    print("saved",STATIC,flush=True)


if __name__=="__main__":
    extract()
