"""A private, source-checked wide projection with the existing native SiLU."""

import importlib.util
import json
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from shared_mlp import ordered, wide
from vllm.config import VllmConfig, set_current_vllm_config

from shared_determinism import m8_native

HERE = Path(__file__).resolve().parent


def load():
    path = Path(wide.__file__)
    base = path.read_text()
    src = base
    for old, new in [
        ("from .kernels import _tile", "from shared_mlp.kernels import _tile"),
        ("from hc_gated.wmma import _sigmoid", "from shared_mlp.ordered import _silu"),
        ("act = y * _sigmoid(y)", "act = _silu(y,3)"),
        ("_epilogue(", "_epilogue_native8("),
        ("_product(", "_product_native8("),
        ("_shared_swiglu_wmma", "_shared_swiglu_native8"),
        ("_shared_down_wmma", "_shared_down_native8"),
        ("def _gate_up(", "def _gate_native8("),
        ("def _down(", "def _down_native8("),
        ("_gate_up if up else _down,", "_gate_native8 if up else _down_native8,"),
    ]:
        assert old in src and new not in src
        src = src.replace(old, new)
    hashes = dict(
        wide=sha256(base.encode()).hexdigest(),
        ordered=sha256(Path(ordered.__file__).read_bytes()).hexdigest(),
        native=sha256(src.encode()).hexdigest(),
    )
    name = "m8_shared_" + hashes["native"][:16]
    dest = HERE / "private" / (name + ".py")
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        dest.write_text(src)
    assert dest.read_text() == src
    spec = importlib.util.spec_from_file_location(name, dest)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, hashes


if __name__ == "__main__":
    mod, hashes = load()
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        patch.object(m8_native, "wide", mod),
        (HERE / (sys.argv[1] + ".jsonl")).open("x") as out,
    ):
        print(json.dumps(dict(kernels=hashes)), file=out, flush=True)
        for r in m8_native.test():
            print(json.dumps(r), file=out, flush=True)
