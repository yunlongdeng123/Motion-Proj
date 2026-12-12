"""Public metric card. Detailed raw evidence remains on the compute host."""
from pair_data import *
def controls(x):
    return dict(n=x['n'],gap_pairs=x['gap_pairs'],gap_mae_m=x['gap'],speed_target_mae_mps=x['v_target'],
        next_speed_mae_mps=x['v_next'],steer_mae_rad=x['steer'],accel_mae_mps2=x['a'],accel_p90_mps2=x['a_p90'],
        side_changed=x['side_change'],mode_changed=x['mode_change'],degraded=x['lost_control'],held_action_delta_1s_m=x['held_1s'],
        A3_matched=x['A3_match'],A9_matched=x['A9_match'],A3_detected=x['A3_detect'],A9_detected=x['A9_detect'])
def main():
    d=read(W/'details.json')
    s=d['sensitivity']
    methods={}
    for name,x in d['metrics'].items():
        m=dict(act=controls(x['guarded']),act_base=controls(x['base']))
        methods[name]=m
        if 'pixels' not in x:continue
        pix=x['pixels']['nonanchor'];ts=x['temporal'];m.update(views=pix['views'],psnr_db=pix['mean_psnr_db'],mae_255=pix['mae_255'],
            ts=ts['native_ts'],ts_including_anchor=x['temporal_full_ts'],ts_reference_jitter_check=ts['ts_if_gt_tji_used'],
            anchor_psnr_db=x['pixels']['bin_anchor']['mean_psnr_db'],side=s['side'][name],
            buffer32=s['guarded'][name]['style_17'],buffer32_base=s['base'][name]['style_17'],
            reset_1s_accel_mae_mps2=s['guarded'][name]['all_10']['a_mae'],
            last50_accel_mae_mps2=s['guarded'][name]['all_81']['stopping50'])
    names=['native','recam','mix','surface']
    bins={}
    for k,c in d['coverage']['accepted_reprojection_by_bin'].items():
        p=d['metrics']['native']['pixels']['bin_'+k]
        bins[k]=dict(views=p['views'],controls=d['metrics']['native']['guarded_bins'][k]['n'],accepted_fraction=c,
            psnr_db={m:d['metrics'][m]['pixels']['bin_'+k]['mean_psnr_db'] for m in names},
            accel_mae_mps2={m:d['metrics'][m]['guarded_bins'][k]['a'] for m in names})
    regions={}
    for k in ['supported','hidden_in_anchor','owner_mismatch','depth_mismatch','out_of_bounds','foreground','static','vehicle_A9','vehicle_A3']:
        by_m={m:d['metrics'][m]['pixels']['region_'+k] for m in names}
        n=by_m['native']['pixels']
        regions[k]=dict(pixels=n,fraction=n/(240*416*240),pooled_psnr_db={m:by_m[m]['pooled_psnr_db'] for m in names})
    assert sum(regions[k]['pixels'] for k in list(regions)[:5])==240*416*240
    assert sum(v['views'] for v in bins.values())==240 and sum(v['controls'] for v in bins.values())==80
    alt=d['exposure']
    sensitivity={m:dict(psnr_db=a['psnr'],act=controls(a['guarded'])) for m,a in alt['results'].items()}
    card=dict(scene='scene-065',anchor_raw=70,scored_raw=[71,150],scored_views=240,scored_states=80,loaded_states=81,
       resolution=[416,240],hz=10,camera_order=CAMS,includes_anchor=False,ts_includes_anchor=False,
       setup='offline matched measured poses, single raw070 S1/35K anchor with local ReCam projection, no feedback',
       ts_protocol='Original WorldLens temporal consistency, average of 3 independent 80-frame camera clips; ts_including_anchor uses 81 frames',
       act_protocol='MAE or counts vs same controller on photographs; frozen SSDLite + Bridge + QueueDriver, zero style, raw070 history included. act_base uses Driver.',
       real_source='photographs enter reference scoring, never rendering; previously trained scene and generated anchor have offline context',
       motion_bins='3D camera centre distance for pixels, front camera distance for control, metres, left inclusive',
       methods={m:methods[m] for m in names},diagnostics={m:methods[m] for m in methods if m not in names},
       motion=bins,regions=regions,geometry=d['geometry'],visibility=d['coverage'],
       exposure_interpolation=dict(**alt['geometry'],results=sensitivity),validation=d['validation'],
       code_sha256={p.name:sha(p) for p in sorted(W.glob('*.py'))},details_sha=sha(W/'details.json'))
    write(W/'summary.json',card)
    print(len(json.dumps(card)),(W/'summary.json').stat().st_size,sha(W/'summary.json'))
if __name__=='__main__':main()
