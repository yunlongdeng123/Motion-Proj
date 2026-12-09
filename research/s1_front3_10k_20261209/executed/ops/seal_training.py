"""Write and verify the isolated run's effective training contract."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "shadow_takeover_20261201"
VIEWS = ROOT.parent / "S1_full_scene_retrain_20261206/prepared/views.json"
VIEW_SHA = "193e3c0afe11e9d551db21a22bf2f7697a6fcb7dc96e2943cd0b534cae2a69f4"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    changes = {
        "source_path": str(ROOT / "inputs"),
        "editable_root": str(ROOT / "evidence"),
        "editable_contract": str(ROOT / "protocol.json"),
        "front3_views": str(VIEWS),
        "front3_views_sha256": VIEW_SHA,
    }
    assert sha(VIEWS) == VIEW_SHA
    assert sha(ROOT / "inputs/transform_matrix.txt") == sha(BASE / "inputs/transform_matrix.txt")
    assert sha(ROOT / "evidence/shadow_evidence.json") == sha(BASE / "evidence/shadow_evidence.json")
    assert sha(ROOT / "protocol.json") == sha(BASE / "protocol.json")
    configuration = json.loads((BASE / "config_C.json").read_text())
    configuration.update(changes)
    config_path = ROOT / "config_C.json"
    encoded = json.dumps(configuration, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if config_path.is_file():
        assert config_path.read_text() == encoded, config_path
    else:
        config_path.write_text(encoded)
    source = {
        str(path.relative_to(ROOT)): sha(path) for folder in ("code", "base_code", "engine")
        for path in sorted((ROOT / folder).rglob("*.py"))
    }
    source.update({
        str(path.relative_to(ROOT)): sha(path) for path in (
            config_path, ROOT / "protocol.json", ROOT / "ops/run_front3.py",
            ROOT / "review/render_milestone.py", ROOT / "review/original_camera_queries.json",
            ROOT / "checks/front3_cpu_inputs.json",
        )
    })
    inputs = json.loads((ROOT / "checks/front3_cpu_inputs.json").read_text())
    assert inputs["status"] == "FRONT3_CPU_INPUTS_VERIFIED", inputs["status"]
    contract = {
        "base_checkpoint_used": False,
        "base_config_sha256": sha(BASE / "config_C.json"),
        "base_formal_protocol_sha256": sha(BASE / "protocol.json"),
        "configuration_changes": changes,
        "fit_views": 480,
        "heldout_views": 117,
        "temporal_split": "raw%5!=4 fit, raw%5==4 held out",
        "warmup_steps": 2000,
        "formal_checkpoints": [5000, 10000],
        "formal_optimizer_updates": 10000,
        "smoke_minimum_training_iteration_wall_seconds": 600,
        "seed": configuration["seed"],
        "native_position_lr_horizon": configuration["position_lr_max_steps"],
        "physical_side_view_identity": "raw, camera, exposure timestamp",
        "historical_front_pixel_priors": "native front observations only",
        "media_transfer": "explicitly approved review PNGs and lightweight JSON only",
        "source_sha256": source,
    }
    (ROOT / "checks/front3_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(json.dumps({"status": "TRAINING_SOURCE_SEALED", "source_files": len(source),
                      "contract_sha256": sha(ROOT / "checks/front3_contract.json")}))


if __name__ == "__main__":
    build()
