"""完成25K横移、原生入口复核和可取回包。"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
OUT = ROOT/'renders/25k_lateral_r2'
sys.path.insert(0, str(ROOT/'ops'))
from run_queue import ENV


def status(phase, **values):
    (ROOT/'lateral25k_state.json').write_text(json.dumps(dict(
        phase=phase, updated_unix=time.time(), keep_on=True, pid=os.getpid(), **values), indent=2))


def native_reference():
    import torch
    from argparse import Namespace
    import render_queries
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    # This control checks the original render entry. Auxiliary instance-field
    # exports are omitted after its RGB has already been generated and saved.
    render_queries.decomposition = lambda *args, **kwargs: None
    render_queries.main(Namespace(checkpoint=str(ROOT/'runs/formal_continue_40k/full_025000.pt'),
        output=str(ROOT/'renders/25k_original_entry_reference'), limit=3, time_mode='native'))


def main():
    started = time.monotonic()
    status('WAITING_FOR_PARALLEL_LATERAL')
    while not (OUT/'render_complete.json').exists():
        assert not (OUT/'failed.json').exists(), 'Lateral renderer failed; inspect preserved log'
        assert time.monotonic()-started < 1800
        time.sleep(3)
    status('VERIFYING_ORIGINAL_RENDER_ENTRY')
    with (ROOT/'lateral25k_reference.log').open('x') as log:
        result = subprocess.run([str(ROOT/'env/bin/python'), '-u', __file__, '--reference'],
            cwd=ROOT/'vendor/drivestudio', env=dict(ENV, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'),
            stdout=log, stderr=subprocess.STDOUT)
    assert result.returncode == 0, 'Original entry control failed'
    checks = []
    for camera in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
        reference = ROOT/'renders/25k_original_entry_reference/119/yaw+0'/camera/'rgb.png'
        image = OUT/'119/yaw+0'/camera/'rgb.png'
        a = np.array(Image.open(reference), dtype=np.int16)
        b = np.array(Image.open(image), dtype=np.int16)
        error = abs(a-b)
        assert error.max() <= 1, (camera, int(error.max()))
        checks.append(dict(camera=camera, max_gray=int(error.max()), mae_gray=float(error.mean())))
    (OUT/'native_entry_validation.json').write_text(json.dumps(dict(status='PASSED',
        same_checkpoint=True, same_physical_camera=True, rows=checks, reference_forward_count=3,
        optimizer_updates=0, output_only_auxiliary_export_disabled=True), indent=2))
    status('CPU_PACKAGING')
    with (ROOT/'lateral25k_package.log').open('x') as log:
        result = subprocess.run([str(ROOT/'env/bin/python'), str(ROOT/'ops/package_lateral_results.py')],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'),
            stdout=log, stderr=subprocess.STDOUT)
    assert result.returncode == 0, 'Lateral packaging failed'
    status('READY_FOR_LOCAL_DELIVERY', package=str(ROOT/'lateral25k_display_and_fields.zip'))


if __name__ == '__main__':
    if '--reference' in sys.argv:
        native_reference()
    else:
        try:
            main()
        except BaseException:
            status('FAILED_ENGINEERING', traceback=traceback.format_exc())
            raise
