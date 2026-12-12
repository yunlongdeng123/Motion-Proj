"""Download only six StreetWorld traffic metadata fields and the map on AutoDL."""
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent / "data"
REVISION = '830f6f5066dae7b57a1ff89f32b3fbbd1821a76f'
URL = 'https://huggingface.co/datasets/lvchangfu/streetworld-benchmark/resolve/' + REVISION + '/nuscenes/'
MAP_HASH = '22b16c6f54f06a7e65fb9e2f590aa2077f53d63b7ff5fb2519ab4d6e43dc76c3'
SCENE = '0001'
META_BYTES = 197268
MEMBERS = ['format_version.npy', 'scene.npy', 'camera.npy', 'ego_pose.npy', 'bounding_box.npy', 'object_offset.npy']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get(name, limit=None):
    flags = ['--range', f'0-{limit-1}', '--max-filesize', str(limit)] if limit else []
    return subprocess.check_output(['curl', '-fsSL', '--retry', '2', '--connect-timeout', '10',
                                    '--max-time', '75', *flags, URL+name])


def main():
    ROOT.mkdir(exist_ok=True)
    cache = ROOT/'map_cache.npz'
    if not cache.exists():
        payload = get(cache.name)
        assert sha(payload) == MAP_HASH
        cache.write_bytes(payload)
    assert sha(cache.read_bytes()) == MAP_HASH
    payload = get(SCENE + '.npz', META_BYTES)
    assert len(payload) == META_BYTES
    if (ROOT/'0001.head').exists():
        assert payload == (ROOT/'0001.head').read_bytes()[:META_BYTES]
    receipt = dict(revision=REVISION, scene=SCENE, url=URL, map_sha256=MAP_HASH, range_bytes=META_BYTES,
                   prefix_sha256=sha(payload), members={})
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as dst:
        pos = 0
        for name in MEMBERS:
            sig, _, flags, codec, _, _, crc, packed, unpacked, n, e = struct.unpack_from('<I5H3I2H', payload, pos)
            assert (sig, flags, codec) == (0x04034b50, 0, 8)
            assert payload[pos+30:pos+30+n].decode() == name
            start = pos+30+n+e
            pos = start+packed
            raw = zlib.decompress(payload[start:pos], -15)
            assert len(raw) == unpacked and zlib.crc32(raw) == crc
            receipt['members'][name] = dict(bytes=unpacked, sha256=sha(raw), crc32=f'{crc:08x}')
            dst.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    assert pos == len(payload)
    archive = ROOT/(SCENE+'.npz')
    if archive.exists():
        assert archive.read_bytes() == out.getvalue()
    else:
        archive.write_bytes(out.getvalue())
    receipt['metadata_only_npz_sha256'] = sha(out.getvalue())
    (ROOT/'metadata_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
