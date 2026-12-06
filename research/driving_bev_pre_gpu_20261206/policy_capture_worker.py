"""Run the frozen worker with a forward-output tap, retaining its plan/state math."""
import sys
import os
from pathlib import Path

from driving_lab.common import VENDOR, sha

sys.path.insert(0, str(VENDOR))
path = VENDOR/'policy_worker.py'
source = path.read_text(encoding='utf-8')
needle = 'model=module.MMLabPolicy(kind);official=model.parser'
assert source.count(needle) == 1
source = source.replace(needle, 'model=module.MMLabPolicy(kind);from driving_lab.perception import install_capture;install_capture(model);official=model.parser')
if os.environ.get('DRIVING_POLICY_CAP_MIB'):
    cap=int(os.environ['DRIVING_POLICY_CAP_MIB'])
    assert 2048<=cap<=6144
    marker="cap=4096 if kind=='ltf' else 6144"
    assert source.count(marker)==1
    source=source.replace(marker,'cap='+str(cap))
namespace = dict(__name__='__main__', __file__=str(path))
exec(compile(source, str(path)+'[box-capture]', 'exec'), namespace)
