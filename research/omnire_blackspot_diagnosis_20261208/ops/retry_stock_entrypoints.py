"""Import-check original training entrypoints with logging deps isolated; no train."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
sys.path.insert(0,str(ROOT/'ops'))
from run_queue import ENV
env=ENV.copy();env['PYTHONPATH']=str(ROOT/'stock_cli_deps');env['WANDB_MODE']='disabled'
record=json.loads((ROOT/'repro_prepared/stock_entrypoints.json').read_text())
for row in record['commands']:
    env['PYTHONPATH']=row['cwd']+':'+str(ROOT/'stock_cli_deps')
    row['environment']={'PYTHONPATH':env['PYTHONPATH'],'WANDB_MODE':'disabled'}
    result=subprocess.run([row['argv'][0],row['argv'][1],'--help'],cwd=row['cwd'],env=env,capture_output=True)
    (ROOT/'repro_prepared'/(row['name']+'_help_r3.log')).write_bytes(result.stdout+result.stderr)
    row['help_returncode']=result.returncode
    row['started_training']=False
record['environment']['PYTHONPATH']='per-command repository root followed by stock_cli_deps'
record['isolated_logging_dependency']='wandb==0.17.9 in stock_cli_deps; no enable_wandb flag'
record['status']='CLI_READY_NOT_TRAINED' if all(x['help_returncode']==0 for x in record['commands']) else 'CLI_IMPORT_FAILED_NOT_TRAINED'
(ROOT/'repro_prepared/stock_entrypoints_r3.json').write_text(json.dumps(record,indent=2)+'\n')
if record['status']=='CLI_READY_NOT_TRAINED':
    (ROOT/'repro_prepared/stock_entrypoints_ready.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
