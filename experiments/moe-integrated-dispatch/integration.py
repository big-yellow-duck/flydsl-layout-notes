"""Common inputs and the original selectors for the two integration checks."""

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(HERE.parent / "nvfp4-moe-rdna3")]

import changing
import check
import compare
import compare_expert_ownership as ownership
import replay

KINDS = ("bf16", "nvfp4")
QWEN = (compare.H, compare.E, compare.I, compare.TOP)
BF = ownership.ROOT
NV = compare.LESSONS
POLICIES = {
    "bf16": {
        str(path.parent.relative_to(BF).parent / path.parent.name[:2]): path
        for path in ownership.lesson_paths(
            SimpleNamespace(track="dispatch", candidate=None)
        )
    },
    "nvfp4": {label: compare.module_path(label) for _, label in replay.POLICY},
}
CAPSTONES = {
    "bf16": BF / "07-integrated-dispatch/solution.py",
    "nvfp4": NV / "11-integrated-dispatch/solution.py",
}


@cache
def load(path):
    name = "lesson_" + compare.digest(path)[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def original(kind, shape):
    if kind == "bf16":
        return next(iter(ownership.select(POLICIES[kind], shape, "dispatch")))
    original_label = replay.choose(shape[0])
    return {
        "decode/small/07": "decode/small/08",
        "prefil/medium/06": "decode/batched/09",
    }.get(original_label, original_label)


def pair(kind, shape):
    auto = load(CAPSTONES[kind])
    preset = auto.select_config(*shape)
    assert preset.value == original(kind, shape)
    fixed = load(POLICIES[kind][preset.value])
    if shape[0]:
        check_workspace_specs(fixed, auto, shape, preset)
    return preset, {"original": fixed, "integrated": auto}


def check_workspace_specs(fixed, auto, shape, preset):
    expected = specs(auto, shape, preset)
    assert expected == specs(auto, shape)
    if hasattr(fixed, "prepare_palette"):
        # Only integrated dispatch still builds its table in scratch.
        expected.pop("palette")
    assert specs(fixed, shape) == expected


def shared_workspace(modules, shape):
    """Share activation and contribution storage across serial graph replays."""
    fixed = modules["original"]
    views = allocate(modules["integrated"], shape)
    if hasattr(fixed, "prepare_palette"):
        kwargs = {"workspace13": views["activated"], "workspace2": views["parts"]}
    else:
        kwargs = {"workspace": views}
    return views, {"original": kwargs, "integrated": {"workspace": views}}


def specs(module, shape, *config):
    if hasattr(module, "workspace_shapes"):
        _, views = compare.workspace_args(module, shape, device="meta")
        return {name: (tuple(t.shape), t.dtype) for name, t in views.items()}
    return {
        name: (size, dtype)
        for name, size, dtype in module._workspace_spec(shape, *config)
    }


def allocate(module, shape, *config):
    return {
        name: torch.empty(size, dtype=dtype, device="cuda")
        for name, (size, dtype) in specs(module, shape, *config).items()
    }


def sources():
    paths = {
        *CAPSTONES.values(),
        *(path.with_name("practice.py") for path in CAPSTONES.values()),
        *(p for policy in POLICIES.values() for p in policy.values()),
        *(Path(m.__file__) for m in (changing, check, compare, ownership, replay)),
        Path(__file__),
    }
    return {str(p.relative_to(ROOT)): compare.digest(p) for p in sorted(paths)}


def report(driver):
    return {
        "software": compare.metadata(SimpleNamespace(variants=[])),
        "sources": sources(),
        "driver": compare.digest(Path(driver)),
    }


def save(path, data):
    if path:
        path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        print(json.dumps(data, indent=2))
