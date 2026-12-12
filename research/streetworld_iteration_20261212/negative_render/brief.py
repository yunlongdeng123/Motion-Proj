"""Compact handoff. No source images, point clouds, model arrays or trajectories."""
from capture_negative import *


def summary():
    report=read(OUT/"evidence.json")["results"]
    control=read(OUT/"capture.json")
    receipt=read(OUT/"integrity.json")
    ray=read(OUT/"ray_check.json")
    config=read(OUT/"protocol.json")
    diff={k:sha(OUT/k) for k,v in config["code_sha"].items() if sha(OUT/k)!=v}
    results={}
    for case,d in report.items():
        dark=d["layers_dark40"]
        def scores(key):
            return {k:v for k,v in d.get(key,{}).items() if k in
                    ("n","recam","native","off","cut","visible","observed_v2","extended_v2")}
        results[case]=dict(dark={k:dark[k] for k in ("n","transfer_weight","transfer_used","source4_weight",
            "static_owner","static","dynamic_alpha","elevated","body","shell","deck","below","large",
            "receiver","visible_support","z","expected_z","depth_error_m")},
            effect=d["interventions_dark40"],former_effect=d["interventions_former"],
            known_y40=scores("luma_dark40"),fraction_under40=scores("remaining40_former"),
            fraction_under50=scores("remaining50_former"),measured_mae=scores("real_road_mae"),
            measured_dark_mae=scores("real_dark_mae"),heldout_mae=scores("s1_holdout_mae"),
            heldout_dark_mae=scores("s1_holdout_dark_mae"),
            changed_mae=scores("real_observed_v2_edits_mae"),temporal_mae=scores("reprojected_mae"),
            changed_frames=d["per_frame_reference"]["observed_v2"],check=receipt["cases"][case])
    note=dict(code_changes_after_freeze=diff,
              dark_measure="gray<40 within former visible A3 pixels, right view",
              primary="corrected/{case}/{raw:03d}_absent.png",primary_method="observed_v2",
              input_raw=[20,100],evaluation_raw=[101,150],
              exact_original="holdout/{case}/{raw:03d}_absent.png",
              shutter="historical three cameras with per-camera pose",
              controls={k:control[k] for k in ("step","checkpoint_sha","gpu","boot","seconds","source_views",
                           "base_render_calls","peak_reserved","train_updates")},
              compositor_sha=control["code"],
              side_support=read(OUT/"visibility.json")["results"]["dark"],
              audit={r["raw"]:dict(mae=r["gpu"]["mae"],luma=r["gpu"]["luma"],
                   sh0_luma=r["native"]["luma_sh0"],calibrated_luma=r["calibrated"]["luma_sh3"],
                   height_m=r["native"]["height"],range_to_a3_m=r["native"]["distance_source_a3"],
                   within_15cm=r["native"]["mass_within_15cm"]) for r in ray},
              results=results)
    write(OUT/"brief.json",note)
    print("verified",receipt["result"],"GPU seconds",round(control["seconds"],2),"methods changed",diff)
    for case,d in results.items():
        print(case,d["check"],d["measured_mae"],d["changed_mae"])


if __name__=="__main__":
    summary()
