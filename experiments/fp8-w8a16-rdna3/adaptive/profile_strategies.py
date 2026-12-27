"""Collect counters separately from the strategy timing runs."""

import ctypes
import json
import os
import sys
from pathlib import Path

import torch
from bench import activations
from check_shared_tile import shared_tiles
from profile_panels import GROUPS, collect
from refine_strategies import per_step, refine
from strategies import (
    RESULTS,
    candidates,
    layers,
    make_trial,
    matmul_fp8,
    prepare_grouped,
)


def worker(root):
    torch.set_num_threads(4)
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    labels = []
    cases = (
        ("out", 0, (4, 16, 32, 64, 512)),
        ("qkv", 0, (64, 512)),
        ("out", 6, (32, 64)),
        ("out", 3, (256,)),
    )
    mode = os.environ["FP8_PROFILE_MODE"]
    refined = mode == "refined"
    if mode == "shared":
        cases = [(key, 0, (32,)) for key in ("out", "qkv", "qkvz")]
    if refined:
        cases = [(key, 0, (32, 64, 512)) for key in ("out", "qkv")]
    for source, tail, sizes in cases:
        b, s = layers(source, tail)[0]
        raw = prepare_grouped(b)
        for m in sizes:
            x = activations(m, b.shape[1], 6173)
            y = torch.empty((m, b.shape[0]), dtype=x.dtype, device=x.device)
            ref = (x.float() @ b.float().T) * s
            paths = {"base": raw}
            tile = raw.schedule(m)
            if mode == "shared":
                options = {}
                for name, config in shared_tiles(m, tile):
                    paths[name] = make_trial(raw, config, m)
            elif refined:
                options = {}
                for name, config in refine(m, tile):
                    if m == 512 or name in (
                        "reg-16-u2-b",
                        "reg-16-u2-none",
                        "a-k128",
                        "b-n128-k64",
                    ):
                        paths[name] = make_trial(raw, config, m)
                if m == 512:
                    for name, config in per_step(m, tile):
                        paths[name] = make_trial(raw, config, m)
            elif tail:
                options = {"edge": ("tail2", "tail4")}
            else:
                options = {"cache": ("a0b2", "a1b0"), "unroll": ("u2", "u4")}
                if 16 <= m <= 64:
                    options["prefetch"] = ("n32-none", "n32-b", "n32-both")
                    options["grid"] = ("grid-n32-s4", "grid-n16-s2", "block-n16-s2")
                if m >= 32:
                    options["hybrid"] = ("lds32", "a32", "b32", "a16", "b16")
            for family, names in options.items():
                for name, config in candidates(family, tile):
                    if name in names:
                        paths[name] = make_trial(raw, config, m)
            for name, w in paths.items():
                matmul_fp8(x, w, s, out=y)
                torch.testing.assert_close(y.float(), ref, atol=0.0001, rtol=0.004)
                tile = w.schedule(m)
                torch.cuda.synchronize()
                if lib.roctxProfilerResume(ctypes.c_uint64(0)):
                    raise RuntimeError("cannot enable profiler")
                for _ in range(3):
                    matmul_fp8(x, w, s, out=y)
                torch.cuda.synchronize()
                if lib.roctxProfilerPause(ctypes.c_uint64(0)):
                    raise RuntimeError("cannot disable profiler")
                if name != "base" and w.workspace is not None:
                    w.workspace.check()
                labels.append(
                    {
                        "source": source,
                        "suffix": tail,
                        "m": m,
                        "variant": name,
                        "stage": tile.stage_k,
                        "tile": vars(tile),
                    }
                )
    (root / "labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in ("--refined", "--shared"):
        worker(Path(sys.argv[1]))
    else:
        groups = (
            *GROUPS,
            ["SQ_INSTS_LDS_sum", "SQ_WAIT_INST_LDS_sum", "SQ_WAVE_CYCLES_sum"],
        )
        RESULTS.mkdir(exist_ok=True, parents=True)
        mode = sys.argv[1][2:] if len(sys.argv) > 1 else ""
        os.environ["FP8_PROFILE_MODE"] = mode
        records = collect(groups, __file__)
        filename = f"counters-{mode}.json" if mode else "counters.json"
        (RESULTS / filename).write_text(json.dumps(records, indent=2) + "\n")
