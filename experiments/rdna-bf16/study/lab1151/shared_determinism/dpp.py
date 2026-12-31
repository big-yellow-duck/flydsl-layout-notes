"""Build the private DPP-order control directly from the installed kernel source."""

import importlib.util
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "shared_mlp/ordered.py"
SWAPS = [
    ("0x118, 0x114, 0x112, 0x111", "0x111, 0x112, 0x114, 0x118"),
    ("_shared_down_ordered", "_shared_down_dpp1248"),
    ("_shared_swiglu_ordered", "_shared_swiglu_dpp1248"),
    ("_first(", "_first_dpp1248("),
    ("_last(", "_last_dpp1248("),
    ("_first if up else _last,", "_first_dpp1248 if up else _last_dpp1248,"),
    ("_last_lane(", "_reduce_dpp1248("),
    ("_project(", "_project_dpp1248("),
]


def load():
    original = BASE.read_text()
    source = original
    for a, b in SWAPS:
        assert a in source and b not in source
        source = source.replace(a, b)
    restored = source
    for a, b in reversed(SWAPS):
        restored = restored.replace(b, a)
    assert original == restored
    assert original.count(SWAPS[0][0]) == 1
    digest = sha256(source.encode()).hexdigest()
    name = "reversed_shared_" + digest[:12]
    dest = HERE / "private" / f"{name}.py"
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        dest.write_text(source)
    assert dest.read_text() == source
    spec = importlib.util.spec_from_file_location(name, dest)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, {"ordered": sha256(original.encode()).hexdigest(), "dpp": digest}
