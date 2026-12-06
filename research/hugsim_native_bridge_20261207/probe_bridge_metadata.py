import json
from pathlib import Path
root=Path('/root/autodl-tmp/_wsjob')
v=json.loads((root/'s1_multiview_a9_20261204/data/views.json').read_text())
print('view',v[0])
s=json.loads((root/'closed_loop_counterfactual_20261203/assets/scene.json').read_text())
f=next(x for x in s['frames'] if x['raw']==38)
print('frame keys',list(f));print('actor',f['actors'][0]);print('ego',f['ego']);print('camera', {k:v for k,v in f.items() if 'cam' in k})
