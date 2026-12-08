#!/usr/bin/env bash
# Explicit next-stage environment command, never called by CPU preparation.
set -euo pipefail
R=/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=6
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$R/env/bin:/root/autodl-tmp/envs/drivingeditor/bin:$CUDA_HOME/bin:$PATH"
export PYTORCH3D_NO_NINJA=0
export TORCH_CUDA_ARCH_LIST=8.9 FORCE_CUDA=1
"$R/env/bin/python" -c 'import torch; assert torch.cuda.is_available(), "GPU mode required"; print(torch.cuda.get_device_name(0))'
"$R/env/bin/python" -m pip install --no-deps --no-build-isolation "$R/vendor/pytorch3d_from_local_git"
cd "$R/vendor/drivestudio"
"$R/env/bin/python" - <<'PY'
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
PY
# This receipt is environment readiness, not the required 600-second scene smoke.
