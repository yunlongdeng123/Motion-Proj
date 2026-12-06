from pathlib import Path
import sys
import os

root = Path(__file__).resolve().parent
repo = root / 'vendor/HUGSIM'
sys.path[:0] = [str(repo), str(repo / 'sim')]
os.chdir(repo)
import hugsim_env.envs.hug_sim
print('NATIVE_IMPORT_PASSED', flush=True)
