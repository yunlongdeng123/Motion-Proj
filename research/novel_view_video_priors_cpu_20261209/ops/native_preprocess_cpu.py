"""Use official ReCamDriving CPU readers and crop implementation on prepared data."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
import imageio.v2 as imageio
from recamdriving.video import inspect_video,preprocess_frame

ROOT=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')


def main():
    torch.set_num_threads(4)
    path=ROOT/'prepared/source_videos/w064_184.mp4'
    info=inspect_video(path)
    assert (info.frame_count,info.width,info.height)==(121,832,480) and abs(info.fps-10)<.01
    short=inspect_video(ROOT/'prepared/source_videos/key104_143.mp4')
    assert short.frame_count==40 and abs(short.fps-10)<.01
    raw=119;index=raw-64
    reader=imageio.get_reader(path,ffmpeg_params=['-threads','1'])
    actual=None
    # CPU mode has a measured 2GiB cgroup limit. Validate every real frame with
    # the official transform, without simultaneously holding a list and a full stack.
    try:
        for i in range(info.frame_count):
            decoded=reader.get_data(i)
            frame=preprocess_frame(Image.fromarray(decoded))
            assert tuple(frame.shape)==(3,480,832) and torch.isfinite(frame).all()
            restored=np.rint((frame.permute(1,2,0).numpy()+1)*127.5).astype(np.uint8)
            assert np.array_equal(decoded,restored)
            if i==index:actual=restored.copy()
    finally:reader.close()
    assert actual is not None
    expected=np.array(Image.open(ROOT/'prepared/source_frames/119.png'))
    full=ROOT/'prepared/alignment_audit/119_rectified_full.png'
    native=preprocess_frame(Image.open(full))
    official=np.rint((native.permute(1,2,0).numpy()+1)*127.5).astype(np.uint8)
    crop_error=int(abs(official.astype(int)-expected.astype(int)).max())
    assert crop_error==0
    result=dict(status='NATIVE_STREAMING_CPU_PREPROCESS_AND_VIDEO_READ_PASSED',context_frames=info.frame_count,
                key_frames=short.frame_count,frames_individually_validated=121,expected_gpu_tensor_shape=[1,3,121,480,832],fps=info.fps,
                official_crop_to_prepared_png_max_gray=crop_error,native_frame_index_to_raw119=index,
                decoded_tensor_to_frame_max_gray=0,codec_to_prepared_png_mae=float(abs(actual.astype(float)-expected.astype(float)).mean()),
                full_native_tensor_loader='DEFERRED_TO_GPU_MODE_HOST_MEMORY_CHECK',cpu_memory_limit_bytes=2147483648,
                gpu_forwards=0,scientific_generation_results=None)
    (ROOT/'checks/native_preprocess_cpu.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
