"""Materialize the frozen runtime and seal the single-variable experiment before GPU startup."""
import argparse
import json
import shutil
from pathlib import Path
from prepare_boxes import BASE, OUT, ROOT, HUG, STRICT, digest, read, save_json

STAGES={'5000':'formal_2k_to_5k','10000':'formal_5k_to_10k'}


def materialize():
    # Staged experiment files take precedence. The seal verifies exactly which baseline files may differ.
    for name in ('code','base_code','engine','inputs','evidence','review'):
        source=BASE/name
        for item in source.rglob('*'):
            rel=item.relative_to(source)
            if '__pycache__' in rel.parts:
                continue
            dst=ROOT/name/rel
            if dst.exists() or dst.is_symlink():
                continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            if item.is_symlink():
                dst.symlink_to(item.resolve(strict=True),target_is_directory=item.is_dir())
            elif item.is_dir():
                dst.mkdir()
            else:
                shutil.copy2(item,dst)
    for name in ('runs','checks','logs','tmp'):
        (ROOT/name).mkdir(exist_ok=True)
    for name in ('cache','coordination'):
        dst=ROOT/name
        if not dst.exists():
            dst.symlink_to((BASE/name).resolve(strict=True),target_is_directory=True)
    refs={'protocol.json':BASE/'protocol.json','ops/run_front3.py':BASE/'ops/run_front3.py',
          'checks/front3_cpu_inputs.json':BASE/'checks/front3_cpu_inputs.json'}
    for name in ('capture_focus.py','capture_focus_queries.json','screen_geometry.py'):
        refs['review/'+name]=HUG/'review'/name
    for name,src in refs.items():
        dst=ROOT/name
        if not dst.exists():
            shutil.copy2(src,dst)
        assert digest(dst)==digest(src)


def seal():
    import ast
    parent=BASE/'checks/front3_contract.json'
    assert digest(parent)=='b57dece4558b70bd88785a638c9234df40fa6330d34f791f8ab0decef569f39b'
    base=read(parent)
    settings=read(BASE/'config_C.json')
    changes=dict(source_path=str(ROOT/'inputs'),editable_root=str(ROOT/'evidence'),editable_contract=str(ROOT/'protocol.json'),
                 capture_box_mask=str(OUT/'native_capture_mask.npz'),capture_box_receipt=str(OUT/'native_selection.json'))
    config={**settings,**changes}
    assert {k for k in config.keys()|settings.keys() if config.get(k)!=settings.get(k)}==set(changes)
    assert 'initial_static_screen' not in config and 'hugsim_static_seed_only' not in config
    config_path=ROOT/'config_C.json'
    if config_path.exists():
        assert read(config_path)==config
    else:
        save_json(config_path,config)
    source={n:digest(ROOT/n) for n in base['source_sha256']}
    assert {n for n in source if source[n]!=base['source_sha256'][n]}=={'code/train.py','config_C.json'}
    control_text=(BASE/'code/train.py').read_text()
    expected=control_text.replace('from shadow_objectives import rgb_preservation_mask','from shadow_objectives import rgb_preservation_mask\nfrom capture_box_init import apply_capture_mask')
    anchor='        scene,s,d,env,bank,sgcm=native.create(args)\n'
    expected=expected.replace(anchor,anchor+"        if not cli.resume and args.get('capture_box_mask'):\n            selection = apply_capture_mask(s, args.capture_box_mask, args.capture_box_receipt)\n            atomic(out/'capture_box_initialization.json', selection)\n")
    assert ast.dump(ast.parse(expected))==ast.dump(ast.parse((ROOT/'code/train.py').read_text()))
    extra=['code/capture_box_init.py','ops/start_gpu.sh','ops/run_vehicle_boxes.py','ops/prepare_boxes.py','ops/prepare_native.py',
           'ops/check_native_prune.py','ops/prepare_job.py','review/export_holdout.py','review/paired_report.py',
           'review/screen_geometry.py','review/capture_focus.py','review/capture_focus_queries.json',
           'checks/capture_boxes.json','checks/capture_row_mask.npz','checks/native_selection.json','checks/native_capture_mask.npz',
           'checks/cpu_prune.json','checks/depth_support.json','evidence/shadow_evidence.json','evidence/actor_roster.json','cache/road_map.npz']
    ply=sorted((BASE/'inputs').glob('*.ply'))
    assert len(ply)==len(config['dynamic_actor_ids'])+1
    for name in ['explicit_timeline.json','transform_matrix.txt',*[p.name for p in ply]]:
        rel='inputs/'+name
        assert digest(ROOT/rel)==digest(BASE/rel)
        extra.append(rel)
    for dirname in ('calib','image','mask','pose','timestamp','velodyne','sky','dynamic_image','dynamic_masks'):
        assert (ROOT/'inputs'/dirname).resolve(strict=True)==(BASE/'inputs'/dirname).resolve(strict=True)
    for name in extra:
        source[name]=digest(ROOT/name)
    assert read(OUT/'cpu_prune.json')['status']=='PASS_NATIVE_CPU_PRUNE'
    assert source['checks/native_capture_mask.npz']==read(OUT/'native_selection.json')['native_mask_sha256']
    bounds=[Path(config['front3_views']),BASE/'checks/front3_contract.json',HUG/'ops/replay_hugsim_static.py',
            STRICT/'checks/capture_static_mapping.npz',ROOT.parent/'S1_front3_20k_20261209/diag/attribute_occlusion.py',
            BASE/'review/render_milestone.py',BASE/'review/original_camera_queries.json']
    view_file=Path(config['front3_views'])
    assert digest(view_file)==config['front3_views_sha256']
    views=read(view_file)
    cameras=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
    assert {(v['raw'],v['camera']) for v in views}=={(raw,cam) for raw in range(199) for cam in cameras}
    # The calibration file also carries a separate 140-time experiment's split.
    # The frozen S1 loader attaches both side cameras to the native front train/test lists.
    loaded=BASE/'runs/r1/formal_0_to_2k/loaded_protocol.json'
    native=read(loaded)
    assert native['train_raws']==[r for r in range(199) if r%5!=4] and native['validation_raws']==list(range(4,199,5))
    assert len(views)==597 and native['train_views']==480 and native['validation_views']==117
    bounds.append(loaded)
    checkpoints={}
    state=read(BASE/'state.json')
    for step,name in STAGES.items():
        path=Path(state['stages'][name]['checkpoint'])
        receipt=read(Path(str(path)+'.json'))
        assert path.stat().st_size==receipt['bytes'] and digest(path)==receipt['sha256'] and receipt['step']==int(step)
        metric=path.parent/'review'/('step_'+step.zfill(6))/'metrics.json'
        assert read(metric)['checkpoint_sha256']==receipt['sha256'] and read(metric)['heldout']['count']==117
        checkpoints[step]=dict(path=str(path),bytes=receipt['bytes'],sha256=receipt['sha256'])
        bounds.append(metric)
    history=[]
    for name in ('formal_0_to_2k',*STAGES.values()):
        log=Path(state['stages'][name]['run'])/'steps.jsonl'
        bounds.append(log)
        with log.open() as stream:
            for line in stream:
                row=json.loads(line)
                history.append((row['step'],row['raw'],row['camera_name']))
    assert [s for s,_,_ in history]==list(range(1,10001))
    assert {(r,c) for _,r,c in history}=={(r,c) for r in native['train_raws'] for c in cameras}
    contract={**base,'control_contract_sha256':digest(parent),'configuration_changes':{**base['configuration_changes'],**changes},
              'control_checkpoints':checkpoints,'source_sha256':source,'external_sha256':{str(p):digest(p) for p in bounds},
              'treatment':'Prune only ordinary static source lineages inside their capture-frame padded TYPE_VEHICLE box after native initialization and before the first update',
              'dynamic_and_road_policy':'Original S1 dynamic inputs and supplementary road seeds. No reseeding, recoloring or changes to Gaussian capacity.',
              'split_source':'Native front loader and historical 10000 camera draws, both side cameras attached for each front time. The 420 legacy training flags in the calibration file belong to a different experiment.',
              'pre_gpu_ready':True,'formal_start':'from scratch, seed 0','smoke':'R to 2000, cold restore 600 and replay 11 updates, R@2000 to SH, at least 600s total train time, render and attribution',
              'evaluation':{'frames_per_camera':39,'comparators':['three-camera S1 at the identical step'],'saved_rgb_per_arm_per_step':117,
                            'focus':['raw039 left near-static alpha/depth/MAE','raw044 front gray patch','raw049 front magenta','raw119 left measured far-background RGB'],
                            'fit_views':480,'heldout_views':117}}
    target=OUT/'front3_contract.json'
    if target.exists():
        assert read(target)==contract
    else:
        save_json(target,contract)
    print('Sealed',digest(target),len(source),'local assets and',len(bounds),'external identities')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--materialize',action='store_true')
    args=parser.parse_args()
    if args.materialize:
        materialize()
    else:
        seal()
