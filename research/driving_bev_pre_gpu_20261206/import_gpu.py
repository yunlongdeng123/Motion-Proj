"""Import completed extension GPU episodes into the same trajectory-first viewer."""
import argparse
import json

import numpy as np

from driving_lab.common import OUT, read, write
from driving_lab.evidence import EvidenceWorld
from driving_lab.replay import View, reconstruct, package_replay
from driving_lab.build import save_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_folder', type=str)
    args = parser.parse_args()
    from pathlib import Path
    evidence = EvidenceWorld()
    catalog = read(OUT/'catalog.json')
    byid = {c['id']: c for c in catalog}
    view = None
    imported = []
    for path in sorted(Path(args.run_folder).glob('*/episode.json')):
        e = read(path)
        assert 'driving_extension' in e
        assert not any(r['policy'].get('perception', {}).get('fabricated', False) for r in e['rows']), 'CPU fixtures cannot be imported as GPU model outputs'
        e['source_dir'] = str(path.parent)
        e['score'] = read(path.parent/'official_score.json') if (path.parent/'official_score.json').exists() else None
        if view is None:
            view = View(np.asarray(e['rows'][0]['ego_pose_world']))
        key = 'gpu_'+Path(args.run_folder).name+'_'+path.parent.name
        restored = reconstruct(e, evidence)
        case = package_replay(key, restored, evidence, view)
        meta = e['driving_extension']
        case.update(kind='new_model_closed_loop', id=key, map_id='waymo065',
                    variant='GPU '+meta['controller']+' / '+meta['traffic_version'],
                    title=e['model'].upper()+' / '+meta['probe']+' / '+e['case'],
                    comparison_group='gpu_'+e['model']+'_'+e['case']+'_'+meta['probe']+'_'+meta['traffic_version'])
        for i, dec in enumerate(case['decisions']):
            control = e['rows'][i]['policy'].get('control_candidate')
            if control:
                T = np.asarray(e['rows'][i]['ego_pose_world'])
                dec['reachable_plan'] = view.xy(np.asarray(control['reachable_plan_flu_m']) @ T[:2, :2].T+T[:2, 3])
                dec['control_forecast'] = view.xy(np.asarray(control['predicted_execution_flu_m']) @ T[:2, :2].T+T[:2, 3])
                dec['controller_diagnostics'] = control
        byid[key] = save_case(case)
        imported.append(key)
    catalog = list(byid.values())
    write(OUT/'catalog.json', catalog)
    (OUT/'catalog.js').write_text('window.DRIVING_CATALOG='+json.dumps(catalog, ensure_ascii=False, separators=(',', ':'))+';', encoding='utf-8')
    write(OUT/'gpu_import_receipt.json', dict(imported=imported, cases=len(imported)))


if __name__ == '__main__':
    main()
