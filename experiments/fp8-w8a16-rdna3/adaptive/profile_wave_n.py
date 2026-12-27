"""Collect counters separately from the N-group timing runs."""

import ctypes
import json
import sys
from pathlib import Path

import torch
from bench import SNAPSHOT, activations, projection
from profile_panels import GROUPS, collect
from wave_n import RESULTS, Trial, matched, matmul_fp8, prepare_fixed, trials


def worker(root):
    torch.set_num_threads(4)
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    labels = []
    for source in ("out", "qkv"):
        b, s = projection(source, SNAPSHOT)
        raw = prepare_fixed(b)
        rotated = prepare_fixed(b, "rotated")
        for m in (16, 32, 64, 128, 512, 2048):
            x = activations(m, b.shape[1], 6173)
            y = torch.empty((m, b.shape[0]), dtype=x.dtype, device=x.device)
            ref = (x.float() @ b.float().T) * s
            paths = {"plain": raw, "rotated": rotated}
            for v, tile in trials(rotated, m).items():
                if v in (
                    "reg1",
                    "reg2",
                    "private1",
                    "private2",
                    "shared2",
                    "coop2",
                    "coop4",
                    "private-half2",
                ):
                    paths[v] = Trial(**vars(rotated), tile=tile, rows=m)
            if m == 64:
                for v, tile in matched(rotated, m).items():
                    w = raw if v.startswith("plain-") else rotated
                    paths[v] = Trial(**vars(w), tile=tile, rows=m)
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
                labels.append(
                    {
                        "source": source,
                        "m": m,
                        "variant": name,
                        "stage": tile.stage_k,
                        "tile": vars(tile),
                    }
                )
    (root / "labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]))
    else:
        groups = (
            *GROUPS,
            ["SQ_INSTS_LDS_sum", "SQ_WAIT_INST_LDS_sum", "SQ_WAVE_CYCLES_sum"],
        )
        RESULTS.mkdir(exist_ok=True, parents=True)
        records = collect(groups, __file__)
        (RESULTS / "counters.json").write_text(json.dumps(records, indent=2) + "\n")
