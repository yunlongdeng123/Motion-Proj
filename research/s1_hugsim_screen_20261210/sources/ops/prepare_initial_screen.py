"""Freeze HUGSIM's vetted static input in the native S1 three-camera experiment."""

import json
from pathlib import Path

from run_front3 import ROOT, read, sha, write


REFERENCE = ROOT.parent / "S1_front3_10k_20261209"
BOOTSTRAP = ROOT / "checks/hugsim_static_bootstrap.json"
RULE = {"max_sigma_m": 10.0, "min_opacity": 0.005}


def main():
    reference_path = REFERENCE / "checks/front3_contract.json"
    reference = read(reference_path)
    assert reference["fit_views"] == 480 and reference["heldout_views"] == 117
    assert reference["formal_checkpoints"] == [5000, 10000] and not reference["base_checkpoint_used"]
    assert reference["seed"] == 0 and reference["native_position_lr_horizon"] == 30000
    bootstrap = read(BOOTSTRAP)
    assert bootstrap["status"] == "HUGSIM_STATIC_BOOTSTRAP_VERIFIED"
    assert bootstrap["static_rows"] == bootstrap["ground_rows"] + bootstrap["background_rows"]
    assert bootstrap["ground_rows"] > 0 and bootstrap["background_rows"] > 0
    original_ply_sha = sha(REFERENCE / "inputs/points3d.ply")
    assert bootstrap["source_static_ply_sha256"] == original_ply_sha
    assert bootstrap["installed_static_ply_sha256"] == sha(ROOT / "inputs/points3d.ply") != original_ply_sha
    selection = Path(bootstrap["source_selection"])
    assert selection.is_relative_to(ROOT / "checks") and sha(selection) == bootstrap["source_selection_sha256"]
    assert sha(Path(bootstrap["source_world_npz"])) == bootstrap["source_world_npz_sha256"]
    assert sorted(bootstrap["fit_raws"]) == [raw for raw in range(199) if raw % 5 != 4]
    for path in sorted((REFERENCE / "inputs").glob("points3d_dynamic_*.ply")):
        assert sha(ROOT / "inputs" / path.name) == sha(path), path.name
    assert sha(ROOT / "inputs/transform_matrix.txt") == sha(REFERENCE / "inputs/transform_matrix.txt")
    assert sha(ROOT / "evidence/shadow_evidence.json") == sha(REFERENCE / "evidence/shadow_evidence.json")

    changes = {**reference["configuration_changes"],
               "source_path": str(ROOT / "inputs"), "editable_root": str(ROOT / "evidence"),
               "editable_contract": str(ROOT / "protocol.json"),
               "initial_screen_witness_source_path": str(REFERENCE / "inputs"),
               "hugsim_static_seed_only": True, "initial_static_screen": RULE}
    config = {**read(REFERENCE / "config_C.json"), **changes}
    config_path = ROOT / "config_C.json"
    if config_path.exists():
        assert read(config_path) == config, config_path
    else:
        write(config_path, config)
    source = {name: sha(ROOT / name) for name in reference["source_sha256"]}
    modified = {name for name, digest in source.items() if digest != reference["source_sha256"][name]}
    assert modified == {"config_C.json", "code/train.py", "engine/scene/waymo_loader2.py",
                        "base_code/editable_models.py", "review/render_milestone.py"}, modified
    added = ["code/initial_static_screen.py", "ops/prepare_initial_screen.py", "ops/run_initial_screen.py",
             "ops/queue_initial_screen.py", "ops/install_hugsim_static.py", "checks/hugsim_static_bootstrap.json",
             str(selection.relative_to(ROOT)), "review/screen_geometry.py", "review/capture_focus.py",
             "review/capture_focus_queries.json", "review/freeze_capture_focus.py"]
    added.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "ops").glob("*replay*hugsim*.py")))
    coverage = ROOT / "checks/hugsim_static_coverage.json"
    if coverage.exists():
        added.append(str(coverage.relative_to(ROOT)))
    source.update({name: sha(ROOT / name) for name in added})
    contract = {**reference, "reference_contract_sha256": sha(reference_path), "configuration_changes": changes,
                "hugsim_static_bootstrap_sha256": sha(BOOTSTRAP), "hugsim_static_bootstrap": bootstrap,
                "initialized_static_ply_sha256": bootstrap["installed_static_ply_sha256"],
                "witness_source_static_ply_sha256": original_ply_sha, "initial_static_screen": RULE,
                "initial_screen_scope": "HUGSIM scene-065 vetted ground and background RGB weights in source-world metres, followed by a 10 m static sigma and 0.005 opacity check.",
                "ground_seed_policy": "Use the vetted HUGSIM ground support in the combined native S1 static field. Native S1 road supervision remains active.",
                "source_sha256": source}
    output = ROOT / "checks/front3_contract.json"
    if output.exists():
        assert read(output) == contract, output
    else:
        write(output, contract)
    print(json.dumps({"contract_sha256": sha(output), "source_files": len(source), "rule": RULE,
                      "ground_rows": bootstrap["ground_rows"], "background_rows": bootstrap["background_rows"]}))


if __name__ == "__main__":
    main()
