"""Attach verified real-GPU boxes to a separate copy of an archived rollout."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from driving_lab.build import save_case
from driving_lab.common import OUT, RAW, read, sha, write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('capture_folder', type=Path)
    args=parser.parse_args();folder=args.capture_folder
    receipt=read(folder/'complete.json');launch=read(folder/'launch.json')
    assert receipt['status']=='COMPLETE' and receipt['new_rollout'] is False
    assert receipt['max_plan_difference_m']<=1e-5
    original='multiview_uniad_reactive_native'
    source=RAW/'closed_loop/formal_r1/multiview/uniad/reactive/native/episode.json'
    assert sha(source)==launch['source_episode_sha256']
    episode=read(source);case=copy.deepcopy(read(OUT/'cases'/(original+'.json')))
    for i,decision in enumerate(case['decisions']):
        captured=read(folder/f'live_{i:03}.json')
        response=captured['response'];perception=response['perception']
        assert perception['available'] and perception['fabricated'] is False
        assert np.max(abs(np.asarray(response['trajectory_flu_m'])-np.asarray(episode['rows'][i]['policy']['trajectory_flu_m'])))<=1e-5
        decision.update(perception=perception, detector_count=len(perception['boxes']),
                        capture_plan_difference_m=captured['plan_difference_from_archived_m'])
    key='capture_'+original
    case.update(id=key,kind='archived_loop_gpu_capture',title='UniAD / 原闭环补采真实跟踪框',
                variant='归档输入 GPU 识别采集',comparison_group='capture_'+original,
                perception_capture=dict(mode=receipt['mode'],source_episode_sha256=launch['source_episode_sha256'],
                    receipt=str(folder/'complete.json'),new_rollout=False,plan_max_difference_m=receipt['max_plan_difference_m']))
    case['metrics'].update(capture_forward_calls=receipt['forward_calls'],
        captured_tracking_boxes=receipt['live_detections'],capture_plan_max_difference_m=receipt['max_plan_difference_m'])
    entry=save_case(case);catalog=read(OUT/'catalog.json');byid={c['id']:c for c in catalog};byid[key]=entry
    catalog=list(byid.values());write(OUT/'catalog.json',catalog)
    (OUT/'catalog.js').write_text('window.DRIVING_CATALOG='+json.dumps(catalog,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    write(OUT/'recorded_capture_receipt.json',dict(**receipt,case_id=key,source_episode_sha256=launch['source_episode_sha256']))
    print(json.dumps(dict(imported=key,cases=len(catalog),boxes=receipt['live_detections'])))


if __name__=='__main__':main()
