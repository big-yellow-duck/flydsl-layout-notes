"""Profile equal outputs from fixed panels outside the timing process."""

import ctypes
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch
from bench import SNAPSHOT, activations, projection
from profile_panels import GROUPS, collect
from rotation import COMPACT, RESULTS, candidates, matmul_fp8, prepare_fixed


def worker(root):
    torch.set_num_threads(4)
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    labels = []
    for source in ("out", "qkv"):
        b, s = projection(source, SNAPSHOT)
        raw = prepare_fixed(b)
        rotated = prepare_fixed(b, "rotated")
        for m in (1, 16, 32, 64, 128, 256, 512, 2048):
            x = activations(m, b.shape[1], 5543)
            ref = matmul_fp8(x, raw, s)
            y = torch.empty_like(ref)
            variants = list(candidates(m, rotated))
            if m == 512:
                variants.extend(COMPACT)
            for v in variants:
                w = raw if v == "plain" else replace(rotated, variant=v)
                matmul_fp8(x, w, s, out=y)
                # The N64 block staggers K at twice the rate of the N128
                # baseline. Compare the encoding with the same K summation order.
                expected = ref
                if w.schedule(m).block_n != raw.schedule(m).block_n:
                    expected = matmul_fp8(x, replace(raw, variant=v), s)
                    torch.testing.assert_close(
                        y.float(),
                        (x.float() @ b.float().T) * s,
                        rtol=0.004,
                        atol=0.0001,
                    )
                torch.testing.assert_close(
                    y,
                    expected,
                    rtol=0,
                    atol=0,
                    msg=lambda desc, v=v, m=m, source=source: (
                        f"{source}/{m}/{v} {desc}"
                    ),
                )
                torch.cuda.synchronize()
                if lib.roctxProfilerResume(ctypes.c_uint64(0)):
                    raise RuntimeError("cannot enable profiler")
                for _ in range(3):
                    matmul_fp8(x, w, s, out=y)
                torch.cuda.synchronize()
                if lib.roctxProfilerPause(ctypes.c_uint64(0)):
                    raise RuntimeError("cannot disable profiler")
                tile = w.schedule(m)
                labels.append(
                    {
                        "source": source,
                        "m": m,
                        "variant": v,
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
