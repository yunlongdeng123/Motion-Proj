"""将恢复训练的40K完整检查点封装为可无损取回的gzip。"""
from pathlib import Path
import gzip
import hashlib
import json
import time

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
SOURCE = ROOT/'runs/formal_resume_25k_to_40k_20261208/full_040000.pt'
DEST = ROOT/'archives/full_040000.pt.gz'
while not SOURCE.exists():
    state = json.loads((ROOT/'resume_25k_to_40k_20261208_r2/state.json').read_text())
    assert state['phase'] != 'FAILED_ENGINEERING', state
    time.sleep(10)
assert not DEST.exists()
temporary = DEST.with_suffix('.gz.tmp')
started = time.monotonic()
digest = hashlib.sha256()
with SOURCE.open('rb') as source, gzip.open(temporary, 'xb', compresslevel=1) as output:
    for block in iter(lambda: source.read(8 << 20), b''):
        digest.update(block)
        output.write(block)
metadata = dict(source=str(SOURCE), original_bytes=SOURCE.stat().st_size,
    original_sha256=digest.hexdigest(), gzip_bytes=temporary.stat().st_size,
    compression_seconds=time.monotonic()-started)
DEST.with_name(DEST.name+'.json').write_text(json.dumps(metadata, indent=2))
temporary.replace(DEST)
print(json.dumps(metadata), flush=True)
