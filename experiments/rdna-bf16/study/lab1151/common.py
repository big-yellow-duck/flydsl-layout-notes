"""Hardware lab for gfx1151. Same post-load weight, same graph mode for every method."""

import csv, json, torch
from pathlib import Path
from probe import control, capture
from rdna_linear import ops
from rdna_linear.ops import resolve
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from torch.nn import functional as F

ROOT = Path(__file__).parent
if Path(ops.__file__).resolve().parent != ROOT.resolve() / "rdna_linear":
    raise ImportError("Use lab1151/run.sh so the gfx1151 kernel directory is first on PYTHONPATH")
RUNS = ROOT / "runs"
SHAPES = list(csv.DictReader((ROOT.parent / "tuning_shapes.csv").read_text().splitlines()))
PRIOR = json.loads((ROOT / "prior.json").read_text())


def shape(sid):
    return int(SHAPES[sid]["n"]), int(SHAPES[sid]["k"])


def key(m, w):
    return f"gfx1151/{m}/{len(w)}/{w.size(1)}/{w.stride(0)}"


def layer(sid, layout="loaded"):
    n, k = shape(sid)
    if layout == "compact":
        return torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    return control(n, k)[0]


def dispatch(spec):
    if spec == "vllm":
        return rocm_unquantized_gemm_impl
    if spec == "torch":
        return F.linear
    if spec == "mm":
        return lambda x, w: x @ w.T
    op, config = resolve(spec)
    return lambda x, w: op(x, w, config)


def preset(m, n, k):
    stage = min(256, k & -k)
    if m <= 16:
        out = [
            dict(kernel="prefetch", stage_k=stage, group_tile_n=16, waves_n=1, pad=-1),
            dict(kernel="prefetch", stage_k=min(512, k & -k)),
        ]
        if n % 16 == 0:
            out.append(dict(kernel="local_k", stage_k=stage, waves_k=4))
        if m <= 8:
            out.insert(
                0,
                dict(
                    kernel="dot",
                    cols=1,
                    lanes=32,
                    waves=4,
                    chains=1,
                    cache=1,
                    store_cache=0,
                ),
            )
        return out
    return [
        dict(
            kernel="prefetch",
            group_tile_m=128,
            group_tile_n=128,
            waves_m=4,
            waves_n=2,
            stage_k=min(64, stage),
            pad=-1,
            group_m=-4,
        ),
        dict(
            kernel="prefetch",
            group_tile_m=64,
            group_tile_n=64,
            waves_m=2,
            waves_n=2,
            stage_k=min(128, stage),
            pad=-1,
            group_m=-4,
            schedule=1,
        ),
    ]
