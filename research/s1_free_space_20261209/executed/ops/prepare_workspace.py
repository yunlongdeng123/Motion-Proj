"""Clone unchanged S1 inputs into an isolated job and apply the training hook."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'shadow_takeover_20261201'


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def add_once(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f'The original training source does not match: {old[:85]}')
    return src.replace(old,new)


def training_source(source):
    out = add_once(source, 'from shadow_objectives import rgb_preservation_mask',
                   'from shadow_objectives import rgb_preservation_mask\nfrom free_space import FreeSpaceLoss')
    out = add_once(out, "    engineering=cli.phase in ['smoke','replay']\n    if cli.evaluate_only:",
                   "    engineering=cli.phase in ['smoke','replay']\n"
                   "    free_space_spec=read(ROOT/'experiment.json')['free_space']\n"
                   "    free_space=FreeSpaceLoss(ROOT/'free_space_cache', b.scale, train_raws=TRAIN, **free_space_spec) if not cli.evaluate_only else None\n"
                   "    if cli.evaluate_only:")
    out = add_once(out,"            if step%args.editable_body_interval==0:\n",
                   "            empty,empty_stats=free_space.loss(b,cam,shift)\n"
                   "            loss+=empty;non_rgb+=empty;stats.update(empty_stats)\n"
                   "            if step%args.editable_body_interval==0:\n")
    out = add_once(out, "    ap.add_argument('--shadow-geometry'",
                   "    ap.add_argument('--checkpoint-only',action='store_true')\n    ap.add_argument('--shadow-geometry'")
    out = add_once(out, '    start=time.time();upper=max(cli.until,first+10000) if cli.min_seconds else cli.until;rolling=[]',
                   '    start=time.time();upper=max(cli.until,first+10000) if cli.min_seconds else cli.until\n'
                   '    active_wall=active_cuda=0.\n'
                   '    event_start=torch.cuda.Event(enable_timing=True);event_end=torch.cuda.Event(enable_timing=True)')
    out = add_once(out, "        with phase(False,'optimizer_iteration'):\n",
                   "        with phase(False,'optimizer_iteration'):\n"
                   "            active_start=time.perf_counter();event_start.record()\n")
    out = add_once(out, "            counters['optimizer_updates']+=1\n",
                   "            counters['optimizer_updates']+=1\n"
                   "            event_end.record();event_end.synchronize()\n"
                   "            active_wall+=time.perf_counter()-active_start\n"
                   "            active_cuda+=event_start.elapsed_time(event_end)/1000\n")
    out = add_once(out, "                'wall_seconds':time.time()-start,'stats':stats}",
                   "                'wall_seconds':time.time()-start,'active_training_wall_seconds':active_wall,"
                   "'training_cuda_event_seconds':active_cuda,'stats':stats}")
    out = add_once(out,
                   '                evaluate(b,step,frames=[38,112,119,170] if engineering or step<10000 else None)\n'
                   '                export(b,step,frames=[38,112,119,170] if engineering else (None if step in [10000,20000] else SENTINELS))',
                   '                if not cli.checkpoint_only:\n'
                   '                    evaluate(b,step,frames=[38,112,119,170] if engineering or step<10000 else None)\n'
                   '                    export(b,step,frames=[38,112,119,170] if engineering else (None if step in [10000,20000] else SENTINELS))')
    out = add_once(out, '        if step>=cli.until and time.time()-start>=cli.min_seconds:break',
                   '        if step>=cli.until and active_wall>=cli.min_seconds and active_cuda>=cli.min_seconds:break')
    out = add_once(out,
                   "        if not (out/f'eval/{step:06d}/metrics.json').exists():evaluate(b,step,frames=[38,112,119,170] if engineering or cli.phase=='warmup' else None)\n"
                   "        if not (out/f'interfaces/{step:06d}/summary.json').exists():export(b,step,frames=[38,112,119,170] if engineering or cli.phase=='warmup' else None)",
                   "        if not cli.checkpoint_only:\n"
                   "            if not (out/f'eval/{step:06d}/metrics.json').exists():evaluate(b,step,frames=[38,112,119,170] if engineering or cli.phase=='warmup' else None)\n"
                   "            if not (out/f'interfaces/{step:06d}/summary.json').exists():export(b,step,frames=[38,112,119,170] if engineering or cli.phase=='warmup' else None)")
    out = add_once(out, "'wall_seconds':time.time()-start,'counters':counters,'checkpoint':str(target)",
                   "'wall_seconds':time.time()-start,'active_training_wall_seconds':active_wall,"
                   "'training_cuda_event_seconds':active_cuda,'counters':counters,'checkpoint':str(target)")
    return out


def main():
    for subfolder in ('logs','evidence','checks','runs','tmp','frozen_original'):
        (ROOT/subfolder).mkdir(exist_ok=True)
    original = SOURCE/'code/train.py'
    original_text = original.read_text(encoding='utf-8')
    trainer = training_source(original_text)
    for folder in ('code','base_code','engine'):
        if not (ROOT/folder).exists():
            shutil.copytree(SOURCE/folder,ROOT/folder,ignore=shutil.ignore_patterns('__pycache__'))
    if not (ROOT/'cache').exists():
        (ROOT/'cache').symlink_to(SOURCE/'cache',target_is_directory=True)
    inputs=ROOT/'inputs'
    if not inputs.exists():
        inputs.mkdir()
        for p in (SOURCE/'inputs').iterdir():
            if p.name=='transform_matrix.txt':
                shutil.copyfile(p,inputs/p.name)
            else:
                (inputs/p.name).symlink_to(p,target_is_directory=p.is_dir())
    if not (ROOT/'frozen_original/train.py').exists():
        shutil.copyfile(original,ROOT/'frozen_original/train.py')
    shutil.copyfile(ROOT/'ops/free_space.py',ROOT/'code/free_space.py')
    (ROOT/'code/train.py').write_text(trainer,encoding='utf-8')
    original_config=json.loads((SOURCE/'config_C.json').read_text())
    config=dict(original_config,source_path=str(inputs))
    (ROOT/'config_C.json').write_text(json.dumps(config,indent=2))
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    protocol['free_space_experiment']=json.loads((ROOT/'experiment.json').read_text())
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    shutil.copyfile(SOURCE/'evidence/shadow_evidence.json',ROOT/'evidence/shadow_evidence.json')
    receipt={'original_root':str(SOURCE),'native_config_diff':['source_path'],
             'original_train_sha256':hash_file(original),'native_seed':config['seed'],
             'reference_10k_checkpoint':str(SOURCE/'runs/S1/complete_010000.pt')}
    assert config['seed']==0
    (ROOT/'checks/preparation.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
