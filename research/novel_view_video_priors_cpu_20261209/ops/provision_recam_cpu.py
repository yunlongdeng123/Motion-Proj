"""CPU-only preparation: pinned runtime and public weights stay on AutoDL."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
def academic_proxy():
    explicit = os.environ.get('NOVELVIEW_HTTP_PROXY', '')
    if explicit:
        return explicit
    script = Path('/etc/network_turbo')
    match = re.search(r'export http_proxy=([^\s;&]+)', script.read_text()) if script.exists() else None
    return match.group(1) if match else ''


PROXY = academic_proxy()
LOCK = threading.Lock()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def metadata(repo, revision):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({'http': PROXY, 'https': PROXY}))
    with opener.open(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=30) as f:
        return json.load(f)


def fetch(repo, revision, filename, name):
    info = metadata(repo, revision)
    row = next(r for r in info['siblings'] if r['rfilename'] == filename)
    expected = row['lfs']['sha256']
    size = row['lfs']['size']
    destination = ROOT / 'weights' / name
    record = ROOT / 'checks' / (name + '.download.json')
    if destination.exists():
        assert destination.stat().st_size == size
        return dict(path=str(destination), bytes=size, sha256=expected, status='EXISTING')
    partial = destination.with_suffix(destination.suffix + '.partial')
    chunk = 32 * 1048576
    count = (size + chunk - 1) // chunk
    progress = dict(repo=repo, revision=info['sha'], filename=filename, bytes=size,
                    sha256=expected, status='DOWNLOADING_REMOTE_ONLY', verified_chunks={})
    if record.exists() and partial.exists():
        prior = json.loads(record.read_text())
        assert prior['sha256'] == expected and prior['bytes'] == size
        progress = prior
    fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o600)
    os.ftruncate(fd, size)
    started = time.time()

    def get(index):
        start, end = index*chunk, min(size, (index+1)*chunk)-1
        key = str(index)
        if key in progress['verified_chunks']:
            existing = os.pread(fd, end-start+1, start)
            if hashlib.sha256(existing).hexdigest() == progress['verified_chunks'][key]:
                return
        error = None
        for attempt in range(3):
            host = 'hf-mirror.com' if attempt < 2 else 'huggingface.co'
            proxies = {} if attempt < 2 else {'http': PROXY, 'https': PROXY}
            opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
            url = f'https://{host}/{repo}/resolve/{info["sha"]}/{filename}?download=true&part={index}'
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            try:
                h, offset = hashlib.sha256(), start
                with opener.open(request, timeout=45) as f:
                    content_range = f.headers.get('Content-Range', '')
                    assert f.status == 206 and content_range.startswith(f'bytes {start}-{end}/'), content_range
                    while offset <= end:
                        block = f.read(min(1048576, end-offset+1))
                        if not block:
                            break
                        h.update(block)
                        assert os.pwrite(fd, block, offset) == len(block)
                        offset += len(block)
                assert offset == end+1
                with LOCK:
                    progress['verified_chunks'][key] = h.hexdigest()
                    progress['elapsed_seconds'] = time.time()-started
                    write(record, progress)
                return
            except Exception as e:
                error = f'{type(e).__name__}: {str(e)[:180]}'
        raise RuntimeError(f'{name} chunk{index}: {error}')

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(get, range(count)))
        os.fsync(fd)
    finally:
        os.close(fd)
    h = hashlib.sha256()
    with partial.open('rb') as f:
        for block in iter(lambda: f.read(8*1048576), b''):
            h.update(block)
    assert h.hexdigest() == expected and partial.stat().st_size == size
    partial.replace(destination)
    progress.update(status='SHA_VERIFIED_REMOTE_ONLY', elapsed_seconds=time.time()-started)
    write(record, progress)
    return dict(path=str(destination), bytes=size, sha256=expected, revision=info['sha'], status='VERIFIED')


def environment():
    python = ROOT / 'env/bin/python'
    if not python.exists():
        subprocess.run(['/root/miniconda3/bin/python', '-m', 'venv', str(ROOT/'env')], check=True)
    env = dict(os.environ, PIP_NO_CACHE_DIR='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               PIP_CONFIG_FILE='/dev/null', PIP_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple',
               PIP_EXTRA_INDEX_URL='', HTTP_PROXY='', HTTPS_PROXY='', ALL_PROXY='',
               http_proxy='', https_proxy='', all_proxy='')
    # The private venv is independent of existing algorithm environments.
    with (ROOT/'checks/runtime_install.log').open('a') as log:
        subprocess.run([str(python), '-m', 'pip', 'install', 'setuptools>=78', 'wheel'], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
        subprocess.run([str(python), '-m', 'pip', 'install', '-e', str(ROOT/'vendor/ReCamDriving')+'[dev]'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=2400)
    q = subprocess.check_output([str(python), '-c',
        'import sys,torch,torchvision,recamdriving;print(sys.version);print(torch.__version__,torchvision.__version__,torch.cuda.is_available())'], text=True)
    result = dict(status='PINNED_RUNTIME_INSTALLED', python=str(python), versions=q, gpu_calls=0)
    write(ROOT/'checks/runtime_ready.json', result)
    return result


def main():
    write(ROOT/'checks/provisioning_state.json', dict(status='CPU_PROVISIONING', pid=os.getpid(), gpu_inference_allowed=False))
    futures = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures[pool.submit(environment)] = 'runtime'
        futures[pool.submit(fetch, 'Iron-lyk/ReCamDriving', 'dd6cee54801efefa90f7f3e5d76a64ce056967e2', 'ReCamDriving.ckpt', 'ReCamDriving.ckpt')] = 'model'
        futures[pool.submit(fetch, 'Wan-AI/Wan2.1-T2V-1.3B', '37ec512624d61f7aa208f7ea8140a131f93afc9a', 'Wan2.1_VAE.pth', 'Wan2.1_VAE.pth')] = 'vae'
        results = {}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as e:
                results[key] = dict(status='FAILED', error=f'{type(e).__name__}: {e}')
            write(ROOT/'checks/provisioning_state.json', dict(status='CPU_PROVISIONING', results=results, gpu_inference_allowed=False))
    assert all(r['status'] not in ['FAILED'] for r in results.values()), results
    python = str(ROOT/'env/bin/python')
    with (ROOT/'checks/official_cpu_tests.log').open('w') as log:
        subprocess.run([python, '-m', 'pytest', '-q', str(ROOT/'vendor/ReCamDriving/tests')],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    code = '''import json,torch
from pathlib import Path
from recamdriving.pipeline import ReCamDrivingPipeline
r=Path('/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209')
p=ReCamDrivingPipeline.from_pretrained(r/'weights/ReCamDriving.ckpt',vae_path=r/'weights/Wan2.1_VAE.pth',device='cpu',dtype=torch.bfloat16)
n=0
for m in [p.model,p.vae]:
 for t in m.state_dict().values():
  if t.is_floating_point():
   assert torch.isfinite(t).all();n+=t.numel()
(r/'checks/strict_cpu_weight_load.json').write_text(json.dumps(dict(status='STRICT_MODEL_AND_VAE_CPU_LOAD_PASSED',floating_parameters=n,gpu_forwards=0,training_updates=0),indent=2))
print('STRICT_CPU_MODEL_READY',n)
'''
    with (ROOT/'checks/strict_cpu_weight_load.log').open('w') as log:
        subprocess.run([python, '-c', code], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    write(ROOT/'checks/provisioning_state.json', dict(status='MODEL_RUNTIME_CPU_VERIFIED', results=results, gpu_inference_allowed=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write(ROOT/'checks/provisioning_failure.json', dict(error=f'{type(error).__name__}: {error}', gpu_forwards=0))
        raise
