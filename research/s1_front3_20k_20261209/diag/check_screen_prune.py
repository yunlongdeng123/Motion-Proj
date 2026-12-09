"""Exercise the exact checkpoint-bound densification methods on a CPU fixture."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


METHODS = {
    "densification_postfix", "densify_and_clone", "densify_and_split", "densify_and_prune",
}
ATTRIBUTES = {
    "xyz": "_xyz", "f_dc": "_features_dc", "f_rest": "_features_rest", "opacity": "_opacity",
    "scaling": "_scaling", "rotation": "_rotation", "t": "_t", "scaling_t": "_scaling_t",
    "velocity": "_velocity",
}


class CPUTorch:
    cuda = SimpleNamespace(empty_cache=lambda: None)

    @staticmethod
    def zeros(*args, device=None, **kwargs):
        return torch.zeros(*args, device="cpu", **kwargs)

    def __getattr__(self, name):
        return getattr(torch, name)


def native_functions(source):
    tree = ast.parse(source)
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GaussianModel")
    nodes = [node for node in model.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    assert {node.name for node in nodes} == METHODS
    namespace = {
        "torch": CPUTorch(),
        "lineage_after_append": lambda *_: None,
        "build_rotation": lambda q: torch.eye(3).expand(len(q), 3, 3),
    }
    exec(compile(ast.Module(nodes, type_ignores=[]), "native_gaussian_model.py", "exec"), namespace)
    return {name: namespace[name] for name in METHODS}


class Fixture:
    contract = False
    T = 1.0
    percent_dense = 0.01
    big_point_threshold = 0.1
    t_grad = False
    no_time_split = True
    scaling_inverse_activation = staticmethod(torch.log)
    scaling_t_inverse_activation = staticmethod(torch.log)

    def __init__(self):
        self._xyz = torch.zeros((2, 3))
        self._features_dc = torch.zeros((2, 1, 3))
        self._features_rest = torch.zeros((2, 15, 3))
        self._opacity = torch.full((2, 1), torch.logit(torch.tensor(.1)))
        self._scaling = torch.full((2, 3), torch.log(torch.tensor(.02)))
        self._rotation = torch.tensor([[1., 0., 0., 0.]] * 2)
        self._t = torch.zeros((2, 1))
        self._scaling_t = torch.zeros((2, 1))
        self._velocity = torch.zeros((2, 3))
        self.max_radii2D = torch.tensor([12., 2.])
        self.xyz_gradient_accum = torch.zeros((2, 1))
        self.t_gradient_accum = torch.zeros((2, 1))
        self.denom = torch.ones((2, 1))
        self.calls = []
        self.appends = []

    get_xyz = property(lambda self: self._xyz)
    get_opacity = property(lambda self: self._opacity.sigmoid())
    get_scaling = property(lambda self: self._scaling.exp())
    get_scaling_t = property(lambda self: self._scaling_t.exp())
    get_t = property(lambda self: self._t)
    get_inst_velocity = property(lambda self: self._velocity)

    def cat_tensors_to_optimizer(self, tensors):
        self.appends.append(len(tensors["xyz"]))
        return {key: torch.cat((getattr(self, ATTRIBUTES[key]), value)) for key, value in tensors.items()}

    def prune_points(self, mask):
        self.calls.append(mask.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.train_root.resolve()
    name = "engine/scene/gaussian_model.py"
    source = (root / name).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    contract = json.loads((root / "checks/front3_contract.json").read_text())
    assert digest == contract["source_sha256"][name]
    config = json.loads((root / "config_C.json").read_text())
    threshold = config["size_threshold"] // config["resolution_scales"][0]
    NativeFixture = type("NativeFixture", (Fixture,), native_functions(source))
    control, main_path = NativeFixture(), NativeFixture()
    for variant, prune_only in ((control, True), (main_path, False)):
        variant.densify_and_prune(config["densify_grad_threshold"], config["thresh_opa_prune"],
                                1.0, threshold, config["densify_grad_t_threshold"], prune_only=prune_only)
    assert control.calls[-1] == [True, False]
    assert main_path.appends == [0, 0] and main_path.calls[-1] == [False, False]
    assert main_path.max_radii2D.tolist() == [0., 0.]
    receipt = {
        "status": "SCREEN_RADIUS_PRUNE_GAP_REPRODUCED_ON_NATIVE_CPU_METHODS",
        "executed_source_sha256": digest,
        "fixture_radius_before_densify_px": [12, 2],
        "threshold_px": threshold,
        "fixture_opacity": .1,
        "fixture_world_sigma": .02,
        "new_rows_from_clone_and_split": main_path.appends,
        "prune_only_control": control.calls[-1],
        "native_densify_then_prune": main_path.calls[-1],
        "radius_at_native_prune_px": main_path.max_radii2D.tolist(),
        "training_or_model_updates": 0,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
