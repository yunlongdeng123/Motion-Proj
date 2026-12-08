import sys
sys.path.insert(0,"/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208/vendor/drivestudio")
import torch,gsplat,pytorch3d
from pytorch3d.ops import knn_points
from gsplat.rendering import rasterization
from models.trainers import MultiTrainer
assert gsplat.__version__=='1.3.0'
x=torch.rand(1,16,3,device='cuda');knn_points(x,x,K=3)
# Force gsplat lazy CUDA compilation and verify finite forward/backward.
means=torch.tensor([[0.,0.,3.]],device='cuda',requires_grad=True)
rgb,a,info=rasterization(means=means,quats=torch.tensor([[1.,0.,0.,0.]],device='cuda'),
    scales=torch.full((1,3),.1,device='cuda'),opacities=torch.tensor([.8],device='cuda'),
    colors=torch.tensor([[.2,.3,.4]],device='cuda'),viewmats=torch.eye(4,device='cuda')[None],
    Ks=torch.tensor([[[40.,0.,16.],[0.,40.,16.],[0.,0.,1.]]],device='cuda'),width=32,height=32)
rgb.sum().backward();assert torch.isfinite(rgb).all() and torch.isfinite(means.grad).all()
print('CUDA_ENVIRONMENT_FORWARD_BACKWARD_READY',torch.__version__,gsplat.__version__,pytorch3d.__version__)
