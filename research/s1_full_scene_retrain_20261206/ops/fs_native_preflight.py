"""Original S1 golden pixels and actual updated CUDA camera matrices."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from fs_common import write, sha


def check(r, data, out, config):
    from native_runtime import SOURCE
    assert r.receipt['frozen_helper_sha256'] == config['remote_sources']['native_helper_sha256']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.no_grad():
        for raw in [4, 39, 119, 194]:
            for deleted, name in [(None, 'joint'), (10, 'delete_a9')]:
                cam = r.bundle.scene.get(raw)
                p = r.bundle.render(cam, delete=deleted, aux=False)
                rgb = np.rint(p['render'].permute(1, 2, 0).cpu().numpy().clip(0, 1)*255).astype('uint8')
                path = SOURCE/f'runs/S1/interfaces/010000/{raw:03}/{name}.png'
                golden = np.array(Image.open(path).convert('RGB'))
                delta = abs(rgb.astype('int16')-golden.astype('int16'))
                assert delta.max() <= 1, (raw, name, delta.max())
                rows.append(dict(raw=raw, image=name, max_gray=int(delta.max()), golden_sha256=sha(path)))
        M = np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
        inv = np.linalg.inv(M)
        matrix_rows = []
        from fs_common import perturb
        for v in data.views:
            if v['raw'] != 119:
                continue
            for angle in [-15, 0, 15]:
                T = perturb(np.array(v['T_source_world_from_camera']), np.array(v['T_world_from_ego_exposure']), 0, angle)
                cam = r.camera(v['raw'], np.array(v['K']), T, v['W'], v['H'], v['model_timestamp'])
                actual = cam.c2w.cpu().numpy().astype(float)
                expected = M@T
                expected[:3, :3] /= r.scale
                centre_error = np.linalg.norm((actual[:3, 3]-expected[:3, 3])@inv[:3, :3].T)
                rotation_error = abs(actual[:3, :3]-expected[:3, :3]).max()
                assert centre_error < .0002 and rotation_error < 2e-6
                assert torch.equal(cam.full_proj_transform, cam.world_view_transform@cam.projection_matrix)
                assert torch.allclose(cam.world_view_transform.T@cam.c2w, torch.eye(4, device='cuda'), atol=2e-5, rtol=2e-5)
                matrix_rows.append(dict(camera=v['camera'], yaw_deg=angle, centre_error_m=float(centre_error), rotation_max_error=float(rotation_error)))
    write(out/'receipt.json', dict(status='ORIGINAL_S1_AND_CAMERA_VERIFIED', golden=rows, actual_camera_matrices=matrix_rows))
