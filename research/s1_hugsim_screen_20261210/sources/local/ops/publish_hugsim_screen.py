"""Publish the complete S1 HUGSIM-initialization experiment and verify its Git blobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess


EXPERIMENT = 'S1_front3_hugsim_screen_20261210'
ORIGIN = 'https://github.com/yunlongdeng123/Motion-Proj.git'
BASE_REF = 'refs/heads/research/s1-front3-10k-20261209'
BASE_COMMIT = 'fb2d6e9a79471121751362ba9bdd1b03c56593f5'
BRANCH = 'research/s1-hugsim-screen-20261210'
DESTINATION = PurePosixPath('research/s1_hugsim_screen_20261210')
SCENE = '/root/autodl-tmp/_wsjob/' + EXPERIMENT
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
FOCUS = {(44, 'CAM_FRONT'), (49, 'CAM_FRONT')}
ARCHIVED_RUNTIME = (
    'code/initial_static_screen.py', 'code/train.py', 'base_code/editable_models.py', 'engine/scene/waymo_loader2.py',
    'ops/prepare_initial_screen.py', 'ops/queue_initial_screen.py', 'ops/run_initial_screen.py',
    'ops/install_hugsim_static.py', 'ops/replay_hugsim_static.py',
    'review/render_milestone.py', 'review/screen_geometry.py', 'review/capture_focus.py',
    'review/capture_focus_queries.json', 'review/freeze_capture_focus.py',
)
ARCHIVED_REPORT_TOOLS = (
    'ops/fetch_initial_screen.py',
    'ops/verify_hugsim_coverage_cpu.py',
    'review/build_hugsim_screen.py',
    'review/verify_hugsim_screen.py',
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(body):
    return (json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def read_bytes(path):
    require(0 < path.stat().st_size <= 2**20, f'Unexpected size for lightweight evidence {path}')
    payload = path.read_bytes()
    payload.decode('utf-8')
    return payload


def verify_image(saved, item, digest):
    image = item['name']
    require(PurePosixPath(image).name == image and image.endswith('.png'), f'Unexpected PNG path {image}')
    path = saved / image
    require(0 < item['bytes'] == path.stat().st_size <= 2**20
            and item['sha256'] == digest == sha(path.read_bytes()), f'Unverified local review image {image}')


def validate_focus(step, arm, expected_sha, focus_queries, built, saved, prefix, add):
    folder = saved / f'capture_focus_{arm}'
    manifest = add(f'{prefix}/capture_focus_{arm}_manifest.json', folder / 'manifest.json', expected_sha)
    items = {item['name']: item for item in manifest['files']}
    names = {f'{raw:03d}_{camera}.png' for raw, camera in FOCUS} | {'metrics.json'}
    require(set(items) == names and len(manifest['files']) == len(names), f'Unexpected supplemental files at {step}')
    metrics = add(f'{prefix}/capture_focus_{arm}_metrics.json', folder / 'metrics.json', items['metrics.json']['sha256'])
    rows = {(row['raw'], row['camera']): row for row in metrics['rows']}
    compared = {(row['raw'], row['camera']): row for row in built['capture_focus']}
    binding = {
        'status': 'CAPTURE_FOCUS_EVALUATED', 'step': step, 'optimizer_updates_added': 0,
        'checkpoint_sha256': built['checkpoint_sha256'][arm], 'main_queries_sha256': built['queries_sha256'],
        'main_review_metrics_sha256': built['metrics_sha256'][arm],
        'focus_queries_sha256': focus_queries['sha256'],
        'scoring_region_spec_sha256': focus_queries['region_spec_sha256'],
        'strong_magenta_threshold_gray': focus_queries['strong_magenta_threshold_gray'],
    }
    require(all(metrics[key] == manifest[key] == value for key, value in binding.items())
            and items['metrics.json']['sha256'] == built['capture_focus_metrics_sha256'][arm]
            and (folder / 'metrics.json').stat().st_size == items['metrics.json']['bytes']
            and rows.keys() == compared.keys() == FOCUS
            and len(metrics['rows']) == len(built['capture_focus']) == len(FOCUS),
            f'Checkpoint or query binding differs for the {arm} artifact probes at {step}')
    for query in focus_queries['queries']:
        key = (query['raw'], query['camera'])
        row = rows[key]
        image = f'{key[0]:03d}_{key[1]}.png'
        require(row['image'] == image and row['cohort'] == 'holdout'
                and row['region'] == query['region'] == compared[key]['region']
                and row['observed_png_sha256'] == query['observed_png_sha256'] == compared[key]['sha256']['actual']
                and row['sha256'] == compared[key]['sha256'][arm], f'Supplemental receipt disagrees for {key}')
        verify_image(folder, items[image], row['sha256'])


def bootstrap_evidence(add, contract, report, stage, workspace):
    hashes = contract['source_sha256']
    bootstrap = add('evidence/hugsim_static_bootstrap.json', report / 'hugsim_static_bootstrap.json',
                    contract['hugsim_static_bootstrap_sha256'])
    require(bootstrap['status'] == 'HUGSIM_STATIC_BOOTSTRAP_VERIFIED'
            and bootstrap == contract['hugsim_static_bootstrap']
            and hashes['checks/hugsim_static_bootstrap.json'] == contract['hugsim_static_bootstrap_sha256']
            and bootstrap['installer_source_sha256'] == hashes['ops/install_hugsim_static.py']
            and bootstrap['installed_static_ply_sha256'] == contract['initialized_static_ply_sha256']
            and bootstrap['source_static_ply_sha256'] == contract['witness_source_static_ply_sha256']
            and bootstrap['installed_static_ply'] == SCENE + '/inputs/points3d.ply'
            and bootstrap['source_static_ply'] == contract['configuration_changes']['initial_screen_witness_source_path'] + '/points3d.ply'
            and contract['configuration_changes']['hugsim_static_seed_only'] is True,
            'Installed static PLY or original witness source differs from the executed contract')
    selection = add('evidence/hugsim_static_selection.json', report / 'hugsim_selection.json',
                    bootstrap['source_selection_sha256'])
    fit_raws = [raw for raw in range(199) if raw % 5 != 4]
    fit_keys = {f'{raw:03d}/{camera}' for raw in fit_raws for camera in CAMERAS}
    require(selection['status'] == 'HUGSIM_STATIC_SELECTION_REPLAY_VERIFIED'
            and bootstrap['source_selection_sha256'] == hashes['checks/hugsim_static_selection.json']
            and selection['decoder_source_sha256'] == hashes['ops/replay_hugsim_static.py']
            and selection['mapping_sha256'] == bootstrap['source_world_npz_sha256']
            and selection['fit_raws'] == bootstrap['fit_raws'] == fit_raws
            and selection['heldout_raws_used'] == 0 and selection['fitted_rgb_views'] == 480
            and set(selection['per_fit_view']) == fit_keys
            and all(selection['exact_frozen_match'][key] is True for key in
                    ('measured_centroids', 'distinct_frame_support', 'fitted_physical_camera_queries'))
            and selection['archived_reference']['original_frozen_cloud_matches_final_ply'] is True
            and all(selection['counts'][label]['rows'] == bootstrap[f'{label}_rows'] > 0 for label in ('ground', 'background'))
            and selection['final_static_rows'] == bootstrap['static_rows']
            == bootstrap['ground_rows'] + bootstrap['background_rows'],
            'HUGSIM seed or fitted-camera counts differ from the verified replay')
    frozen_source = workspace / 'deliverables/research/hugsim_alignment_20261206/evidence/frozen_inputs.json'
    add('evidence/hugsim_frozen_input_manifest.json', frozen_source, selection['frozen_manifest_sha256'])
    coverage = add('evidence/hugsim_static_coverage.json', stage / 'checks/hugsim_static_coverage.json',
                   hashes['checks/hugsim_static_coverage.json'])
    require(coverage['status'] == 'HUGSIM_S1_PHYSICAL_VIEW_COVERAGE_VERIFIED'
            and coverage['fit_raws'] == fit_raws and coverage['heldout_raws'] == list(range(4, 199, 5))
            and coverage['catalogue_views'] == 597 and coverage['fit_views'] == 480 and coverage['heldout_views'] == 117
            and coverage['physical_intrinsics_max_diff_px'] < 1e-6
            and coverage['camera_centre_max_error_m'] < 1e-6 and coverage['model_exposure_time_max_diff_s'] < 1e-8,
            'Physical camera/K or split verification differs from the training contract')
    return bootstrap, selection, coverage


def evidence(report, media, stage, reference, workspace):
    files = {}

    def add(name, path, digest=None):
        require(name not in files, f'Duplicate publication path {name}')
        payload = read_bytes(path)
        require(digest is None or sha(payload) == digest, f'SHA-256 mismatch for {path}')
        files[name] = payload
        return json.loads(payload) if name.endswith('.json') else None

    state = add('evidence/terminal_state.json', report / 'remote_state.json')
    require(
        state['status'] == 'remote_train_and_review_complete'
        and state['formal_optimizer_updates'] == state['target_step'] == 10000
        and sorted(state['review_steps']) == [5000, 10000]
        and state['worker_pid'] is None and state['power_actions'] == 0
        and state['attempt'].startswith(SCENE + '/runs/')
        and set(state['formal_camera_counts']) == set(CAMERAS)
        and sum(state['formal_camera_counts'].values()) == 10000,
        'The screened run has not recorded complete 10K training and both milestone reviews',
    )
    contract = add('evidence/contract.json', report / 'contract.json', state['contract_sha256'])
    require(
        contract['formal_optimizer_updates'] == 10000
        and contract['base_checkpoint_used'] is False
        and contract['fit_views'] == 480 and contract['heldout_views'] == 117
        and contract['configuration_changes']['source_path'] == SCENE + '/inputs',
        'Unexpected experiment in frozen contract',
    )
    bootstrap, selection, coverage = bootstrap_evidence(add, contract, report, stage, workspace)
    require(state.get('resumed_contract_sha256', state['contract_sha256']) == state['contract_sha256'],
            'Recovered run differs from the reviewed HUGSIM training contract')
    reference_contract = add('evidence/control_contract.json', reference / 'receipts/front3_contract.json',
                             contract['reference_contract_sha256'])
    reference_config = read_bytes(reference / 'receipts/config_C.json')
    require(sha(reference_config) == reference_contract['source_sha256']['config_C.json'],
            'Wrong reference configuration')
    derived = {**json.loads(reference_config), **contract['configuration_changes']}
    derived_bytes = (json.dumps(derived, indent=2, allow_nan=False) + '\n').encode('utf-8')
    require(sha(derived_bytes) == contract['source_sha256']['config_C.json'],
            'Derived configuration differs from executed configuration')
    files['sources/config_C.json'] = derived_bytes
    screens = state['initial_screens']
    initial_sha = screens['formal_0_to_2k']['sha256']
    require(initial_sha == screens['smoke']['sha256'], 'Formal and smoke initialization differ')
    screen = add('evidence/initial_static_screen.json', report / 'initial_screen.json', initial_sha)
    require(
        screen['status'] == 'INITIAL_STATIC_SCREEN_COMPLETE' and screen['step'] == 0
        and screen['optimizer_updates'] == 0
        and contract['initial_static_screen'] == {'max_sigma_m': 10.0, 'min_opacity': .005}
        and all(screen['thresholds'][key] == value for key, value in contract['initial_static_screen'].items())
        and screen['static_rows']['before'] == bootstrap['static_rows']
        and screen['static_rows']['after'] + screen['static_rows']['removed'] == bootstrap['static_rows']
        and screen['observed_road_seed_rows'] == {'before': 0, 'after': 0, 'removed': 0},
        'Initial screen is not bound to the frozen thresholds',
    )
    step0 = screens['formal_0_to_2k']['vetted_native']['sha256']
    require(step0 == screens['smoke']['vetted_native']['sha256'], 'Smoke and formal vetted RGB initialization differ')
    native = add('evidence/vetted_static_bootstrap.json', report / 'vetted_static_bootstrap.json', step0)
    require(native['status'] == 'HUGSIM_STATIC_NATIVE_INITIALIZATION_VERIFIED' and native['step'] == 0
            and native['source_receipt_sha256'] == contract['hugsim_static_bootstrap_sha256']
            and native['source_ply_sha256'] == bootstrap['installed_static_ply_sha256']
            and native['installed_rgb8_sha256'] == bootstrap['installed_rgb8_sha256']
            and native['static_rows_before_optional_screen'] == bootstrap['static_rows']
            and native['source_ground_rows'] == bootstrap['ground_rows']
            and native['source_background_rows'] == bootstrap['background_rows']
            and native['legacy_appended_road_rows'] == native['native_init_body_rejections'] == 0,
            'Native S1 pre-screen initialization differs from the HUGSIM input')
    smoke = add('evidence/smoke.json', report / 'smoke.json')
    require(
        smoke['status'] == 'PASS_GPU_TRAIN_SAVE_RESTORE_REPLAY_REVIEW'
        and smoke['formal_optimizer_updates'] == 0
        and smoke['training_iteration_wall_seconds'] >= 600 and smoke['training_cuda_event_seconds'] > 0
        and smoke['checkpoint_step'] == 600 and smoke['replay_through_step'] == 611,
        'Complete GPU smoke and recovery evidence is required',
    )

    for relative in ARCHIVED_RUNTIME:
        path = stage / relative
        add(f'sources/{relative}', path, contract['source_sha256'][relative])
    for relative in ('ops/run_front3.py', 'review/original_camera_queries.json'):
        add(f'sources/{relative}', reference / 'stage' / relative, contract['source_sha256'][relative])
    for relative in ARCHIVED_REPORT_TOOLS:
        add(f'sources/local/{relative}', stage / relative)
    initial_report_tool = workspace / '_remote/S1_front3_initial_screen_20261210/stage/review/build_initial_screen.py'
    add('sources/local/review/build_initial_screen.py', initial_report_tool)
    prior_capture = workspace / '_remote/S1_front3_capture_screen_20261210/stage/review'
    for name in ('build_capture_screen.py', 'verify_capture_screen.py'):
        add(f'sources/local/review/{name}', prior_capture / name)
    add('sources/local/ops/publish_hugsim_screen.py', Path(__file__))

    query_name = 'review/capture_focus_queries.json'
    focus_queries = json.loads(files[f'sources/{query_name}'])
    focus_queries['sha256'] = contract['source_sha256'][query_name]
    require({(q['raw'], q['camera']) for q in focus_queries['queries']} == FOCUS
            and len(focus_queries['queries']) == len(FOCUS)
            and focus_queries['main_queries_sha256'] == contract['source_sha256']['review/original_camera_queries.json'],
            'Frozen supplemental and main camera queries differ')

    expected_heldout = {(raw, camera) for raw in range(4, 199, 5) for camera in CAMERAS}
    metrics_by_step = {}
    focus_by_step = {}
    early_by_step = {}
    checkpoint_digests = {}
    for step in (5000, 10000):
        name = f'step_{step:06d}'
        prefix = f'evidence/{name}'
        saved = media / 'review' / name
        published = report / name
        training = state['stages'][{5000: 'formal_2k_to_5k', 10000: 'formal_5k_to_10k'}[step]]
        review = state['stages'][f'formal_{step // 1000}k_review']
        require(
            training['run'].startswith(SCENE + '/runs/') and training['completed_step'] == step
            and training['checkpoint'] == f"{training['run']}/complete_{step:06d}.pt"
            and review['step'] == step and review['delivery'] == f"{training['run']}/review/{name}/delivery.json",
            f'Missing terminal review at {step}',
        )
        delivery = add(f'{prefix}/delivery.json', saved / 'delivery.json')
        items = {item['name']: item for item in delivery['files']}
        require(
            delivery['step'] == step and len(delivery['files']) == len(items) == 19,
            f'Unexpected review file count at {step}',
        )
        render = add(f'{prefix}/render_metrics.json', saved / 'metrics.json', items['metrics.json']['sha256'])
        require(
            render['status'] == 'MILESTONE_EVALUATED' and render['step'] == step
            and render['restored_optimizer_updates'] == step
            and render['optimize_updates'] == 0
            and len(render['probes']) == 18 and render['heldout']['count'] == 117
            and {(row['raw'], row['camera']) for row in render['heldout']['rows']} == expected_heldout,
            f'Unexpected or incomplete native evaluation at {step}',
        )
        pngs = {probe['image']: probe['sha256'] for probe in render['probes']}
        require(set(items) == {*pngs, 'metrics.json'} and len(pngs) == 18,
                f'Review PNG names or counts differ at {step}')
        for image, digest in pngs.items():
            verify_image(saved, items[image], digest)
        require(items['metrics.json']['bytes'] == (saved / 'metrics.json').stat().st_size,
                f'Review metrics size mismatch at {step}')
        checkpoint_digests[str(step)] = render['checkpoint_sha256']
        built = add(f'{prefix}/comparison_metrics.json', published / 'metrics.json')
        browser = add(f'{prefix}/browser_validation.json', published / 'browser_validation.json')
        require(built['step'] == browser['step'] == step and browser['status'] == 'REAL_CHROME_PASSED'
                and browser['metrics_sha256'] == sha(files[f'{prefix}/comparison_metrics.json'])
                and browser['index_sha256'] == sha(read_bytes(published / 'index.html'))
                and browser['main_views_sha256'] == sha(read_bytes(published / 'main_views.html'))
                and {record['width'] for record in browser['records']} == {1440, 780, 375}
                and built['hugsim_static']['bootstrap']['sha256'] == contract['hugsim_static_bootstrap_sha256']
                and built['hugsim_static']['selection']['sha256'] == bootstrap['source_selection_sha256']
                and built['hugsim_static']['coverage']['sha256'] == contract['source_sha256']['checks/hugsim_static_coverage.json']
                and built['queries_sha256'] == render['queries_sha256'] == focus_queries['main_queries_sha256']
                and built['checkpoint_sha256']['screened'] == render['checkpoint_sha256']
                and built['metrics_sha256']['screened'] == items['metrics.json']['sha256'],
                f'Final local rendered report is unverified at {step}')
        for arm in ('screened', 'control'):
            expected = state['screen_diagnostics'][str(step)][arm]['sha256']
            geometry = add(f'{prefix}/geometry_{arm}.json', saved / f'geometry_{arm}.json', expected)
            require(geometry['status'] == 'RAW039_LEFT_GEOMETRY_EVALUATED' and geometry['step'] == step
                    and (geometry['raw'], geometry['camera']) == (39, 'CAM_FRONT_LEFT')
                    and geometry['optimizer_updates_added'] == 0
                    and geometry['checkpoint_sha256'] == built['checkpoint_sha256'][arm]
                    and geometry['review_metrics_sha256'] == built['metrics_sha256'][arm],
                    f'{arm} geometry and visual comparison differ at {step}')
            expected_focus = state['capture_diagnostics'][str(step)][arm]
            require(expected_focus['path'] == f"{training['run']}/review/{name}/capture_focus_{arm}/manifest.json",
                    f'Capture probe output folder differs for {arm} at {step}')
            validate_focus(step, arm, expected_focus['sha256'], focus_queries, built, saved, prefix, add)
        expected_counts = dict.fromkeys(CAMERAS, 39)
        expected_counts.update(all=117, without_threshold_selection_view=116)
        require({key: metrics['views'] for key, metrics in built['holdout'].items()} == expected_counts,
                f'Local held-out camera or aggregate counts differ at {step}')
        metrics_by_step[step] = built['holdout']
        focus_by_step[step] = {row['raw']: row['metrics'] for row in built['capture_focus']}
        early = {(row['raw'], row['camera']): row for row in built['early_native_holdout']}
        require(early.keys() == {(4, 'CAM_FRONT'), (9, 'CAM_FRONT')}, f'Early holdout cases differ at {step}')
        early_by_step[step] = early

    summary = [
        '# S1 使用 HUGSIM 静态筛选初始化', '',
        '```mermaid', 'flowchart LR',
        '    A[Waymo 首回波与逐帧车辆框] --> B[HUGSIM 静态支持筛选]',
        '    E[Waymo 480 张拟合图] --> B', '    B --> C[地面与背景种子]',
        '    C --> D[S1 从零训练与初始筛选]', '    E --> D',
        '    D --> F[5K 与 10K 原机位和几何评估]', '```', '',
        '场景为 Waymo scene-065。正式训练从点云初始化执行 10,000 步。'
        '训练使用 480 个拟合观测，每个里程碑评价 117 个留出观测。', '',
        f"当前速度相关车框筛选得到 {bootstrap['ground_rows']:,} 个地面种子和 {bootstrap['background_rows']:,} 个背景种子。"
        f"S1 第 0 步检查的尺度上限为 {screen['thresholds']['max_sigma_m']:g} m，不透明度下限为 {screen['thresholds']['min_opacity']}，"
        f"检查后保留 {screen['static_rows']['after']:,} 个静态高斯。", '',
        '| 阶段 | 正前有效像素 PSNR | 左前有效像素 PSNR | 右前有效像素 PSNR |', '|---|---:|---:|---:|',
    ]
    for step, values in metrics_by_step.items():
        cells = [f"{values[c]['screened']:.2f} dB（{values[c]['delta']:+.2f}）" for c in CAMERAS]
        summary.append(f'| {step // 1000}K | ' + ' | '.join(cells) + ' |')
    summary.extend(('', '括号内为相对同阶段对照的 PSNR 变化，单位 dB。', '',
                    '| 阶段 | raw044 前视灰团区域 RGB MAE | raw049 前视紫雾区域强紫像素 |', '|---|---:|---:|'))
    for step, cases in focus_by_step.items():
        grey, purple = cases[44], cases[49]
        summary.append(f"| {step // 1000}K | {grey['control']['region_mae_gray']:.2f} → {grey['screened']['region_mae_gray']:.2f}"
                       f" | {purple['control']['strong_magenta_pixels']} → {purple['screened']['strong_magenta_pixels']} |")
    summary.extend(('', '| 阶段 | raw004 前视有效像素 PSNR | raw009 前视有效像素 PSNR |', '|---|---:|---:|'))
    for step, views in early_by_step.items():
        values = [views[(raw, 'CAM_FRONT')] for raw in (4, 9)]
        cells = [f"{item['control']:.2f} → {item['screened']:.2f} dB" for item in values]
        summary.append(f'| {step // 1000}K | ' + ' | '.join(cells) + ' |')
    summary.extend(('', '箭头由同阶段未筛选对照指向 HUGSIM 筛选结果。完整检查点与训练数据留存远端。', '',
                    '免责声明　该对照衡量完整 HUGSIM 初始化方案的合计影响。定向评测固定使用对应实拍原机位。', ''))
    files['README.md'] = '\n'.join(summary).encode('utf-8')
    files['publication_manifest.json'] = encode({
        'status': 'COMPLETE_TRAINING_AND_REVIEW_VERIFIED',
        'base_commit': BASE_COMMIT,
        'branch': BRANCH,
        'control_source_path': 'research/s1_front3_10k_20261209/executed',
        'remote_runtime': SCENE,
        'remote_attempt': state['attempt'],
        'contract_sha256': state['contract_sha256'],
        'hugsim_bootstrap_sha256': contract['hugsim_static_bootstrap_sha256'],
        'hugsim_selection_sha256': bootstrap['source_selection_sha256'],
        'hugsim_frozen_input_manifest_sha256': selection['frozen_manifest_sha256'],
        'physical_camera_coverage_sha256': contract['source_sha256']['checks/hugsim_static_coverage.json'],
        'capture_focus_queries_sha256': focus_queries['sha256'],
        'checkpoint_sha256': checkpoint_digests,
        'artifact_scope': 'Lightweight sources and audited receipts. Remote paths identify retained execution artifacts.',
        'files': [{'path': name, 'bytes': len(payload), 'sha256': sha(payload)}
                  for name, payload in sorted(files.items())],
    })
    return {str(DESTINATION / name): payload for name, payload in files.items()}


def git(checkout, *args, data=None):
    env = dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1', GIT_TERMINAL_PROMPT='0')
    return subprocess.run(['git', '-C', str(checkout), *args], input=data, stdout=subprocess.PIPE,
                          check=True, env=env, timeout=120).stdout


def commit_release(checkout, files):
    branch = git(checkout, 'symbolic-ref', '--short', 'HEAD').decode().strip()
    origin = git(checkout, 'remote', 'get-url', 'origin').decode().strip()
    require(branch == BRANCH and origin == ORIGIN, 'Wrong publication checkout')
    head = git(checkout, 'rev-parse', 'HEAD').decode().strip()
    if head == BASE_COMMIT:
        entries = []
        for name, payload in sorted(files.items()):
            local = checkout / name
            local.parent.mkdir(parents=True, exist_ok=True)
            if local.exists():
                require(local.read_bytes() == payload, f'Conflicting local file {local}')
            else:
                local.write_bytes(payload)
            oid = git(checkout, 'hash-object', '-w', '--stdin', data=payload).decode().strip()
            entries.append(f'100644 {oid}\t{name}\n')
        # Direct index writes preserve binary-exact bytes and bypass inherited Git filters.
        git(checkout, 'update-index', '--index-info', data=''.join(entries).encode('utf-8'))
        staged = git(checkout, 'diff', '--cached', '--name-only', '--no-renames', '-z').decode().split('\0')
        require(set(staged[:-1]) == set(files), 'Git index differs from the verified publication allowlist')
        for name, payload in files.items():
            require(sha(git(checkout, 'cat-file', 'blob', f':{name}')) == sha(payload), f'Wrong index blob {name}')
        git(checkout, 'commit', '-m', 'Archive S1 HUGSIM-screened 5K and 10K reconstruction results')
        head = git(checkout, 'rev-parse', 'HEAD').decode().strip()
    require(git(checkout, 'rev-parse', f'{head}^').decode().strip() == BASE_COMMIT,
            'The publication commit has an unexpected parent')
    changed = git(checkout, 'diff-tree', '--no-commit-id', '--name-only', '--no-renames', '-r', '-z',
                  BASE_COMMIT, head).decode().split('\0')
    require(set(changed[:-1]) == set(files), 'Git commit differs from the verified publication allowlist')
    for name, payload in files.items():
        require(sha(git(checkout, 'cat-file', 'blob', f'{head}:{name}')) == sha(payload), f'Wrong Git blob {name}')
    require(not git(checkout, 'status', '--porcelain', '--untracked-files=all'), 'Publication checkout is not clean')
    return head


def remote_ref(checkout, ref):
    output = git(checkout, 'ls-remote', '--heads', 'origin', ref).decode().strip()
    return output.split()[0] if output else None


def main():
    workspace = Path(__file__).resolve().parents[4]
    default_media = Path('D:/worldsim_artifacts') / EXPERIMENT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path, default=workspace / 'deliverables/research' / EXPERIMENT)
    parser.add_argument('--media', type=Path, default=default_media)
    parser.add_argument('--checkout', type=Path, default=default_media / 'git_publication/checkout')
    parser.add_argument('--reference', type=Path, default=workspace / '_remote/S1_front3_10k_20261209')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Verify local evidence without changing Git.')
    mode.add_argument('--push', action='store_true')
    args = parser.parse_args()

    files = evidence(args.report, args.media, args.stage, args.reference, workspace)
    manifest = sha(files[str(DESTINATION / 'publication_manifest.json')])
    if args.check:
        print(encode({'status': 'EVIDENCE_VERIFIED', 'branch': BRANCH, 'verified_files': len(files),
                      'manifest_sha256': manifest}).decode('utf-8'), end='')
        return
    head = commit_release(args.checkout, files)
    receipt = {
        'status': 'LOCAL_COMMIT_VERIFIED',
        'branch': BRANCH,
        'commit': head,
        'verified_git_blobs': len(files),
        'manifest_sha256': manifest,
    }
    if args.push:
        require(remote_ref(args.checkout, BASE_REF) == BASE_COMMIT, 'Remote base reference changed')
        ref = f'refs/heads/{BRANCH}'
        existing = remote_ref(args.checkout, ref)
        require(existing in (None, head), f'Remote branch already points to {existing}')
        if existing is None:
            git(args.checkout, 'push', 'origin', f'{head}:{ref}')
        require(remote_ref(args.checkout, ref) == head, 'Independent remote ref verification failed')
        receipt['status'] = 'PUSHED_AND_VERIFIED'
        temporary = args.report / 'git.json.tmp'
        temporary.write_bytes(encode(receipt))
        temporary.replace(args.report / 'git.json')
    print(encode(receipt).decode('utf-8'), end='')


if __name__ == '__main__':
    main()
