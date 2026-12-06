from pathlib import Path
from collections import OrderedDict
import numpy as np
from PIL import Image
from fs_common import Sampler, load, sha, split_check, ACTOR_IDS


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.ready = load(self.root/'ready.json')
        assert self.ready['status'] == 'CPU_INPUTS_VERIFIED'
        for key in ('views', 'split', 'supports'):
            p = self.root/(key+('.npz' if key == 'supports' else '.json'))
            assert sha(p) == self.ready[key+'_sha256']
        self.views = load(self.root/'views.json')
        self.split = load(self.root/'split.json')
        split_check(self.split)
        self.sampler = Sampler(self.views)
        self.cache = OrderedDict()

    def verify_files(self):
        for v in self.views:
            for name, expected in v['input_sha256'].items():
                if sha(v[name]) != expected:
                    raise ValueError(f'changed input {v["raw"]} {v["camera"]} {name}')

    def arrays(self, v):
        key = (v['raw'], v['camera'])
        if key not in self.cache:
            rgb = np.array(Image.open(v['image']).convert('RGB')).transpose(2, 0, 1).astype('float32')/255
            instance = np.array(Image.open(v['instance']))
            valid = np.array(Image.open(v['valid'])) > 0
            semantic = np.load(v['semantic']).astype('int64')
            depth = np.load(v['depth'])['depth']
            valid &= (instance != 255) & (semantic != 255)
            valid &= (semantic <= 10) | np.isin(instance, ACTOR_IDS)
            self.cache[key] = (rgb, valid, semantic, instance.astype('int64'), depth)
        self.cache.move_to_end(key)
        while len(self.cache) > 12:
            self.cache.popitem(last=False)
        return self.cache[key]

    def camera(self, r, v):
        return r.camera(v['raw'], np.array(v['K']), np.array(v['T_source_world_from_camera']), v['W'], v['H'], v['model_timestamp'])

    def next(self, r):
        import torch
        v = self.sampler.views[self.sampler.next()]
        arrays = [torch.as_tensor(x, device='cuda') for x in self.arrays(v)]
        return v, self.camera(r, v), arrays
