"""Launch matched or tuned MXFP4 schedules inside rocprofv3 selected regions."""

import argparse
import ctypes
import json
import random
import runpy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from benchmark_interleaved_dequant import INTERLEAVE, TUNING
from benchmark_qwen38_vllm import LESSON, PROJECTIONS, activation, inputs, reference_for


def profiler_control(roctx, enabled):
    function = roctx.roctxProfilerResume if enabled else roctx.roctxProfilerPause
    if function(ctypes.c_uint64(0)):
        raise RuntimeError("ROCTx profiler control failed")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--tuned", type=Path, help="Replay the independently selected schedules"
    )
    parser.add_argument(
        "--projection", choices=("mlp_down", "mlp_gate_up"), action="append"
    )
    parser.add_argument("--m", type=int, nargs="+", default=(128, 512))
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(4)
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    profiler_control(roctx, False)
    roctx.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    lesson = runpy.run_path(str(INTERLEAVE))
    fused = (
        SimpleNamespace(**runpy.run_path(str(LESSON)))
        if args.tuned
        else lesson["_fused"]
    )
    tuned = runpy.run_path(str(TUNING))["select_config"]
    selected = (
        {
            tuple(case["shape"]): case["selected"]
            | {"publish_on_fenced": case["verification_options"]["publish_on_fenced"]}
            for case in json.loads(args.tuned.read_bytes())["cases"]
        }
        if args.tuned
        else None
    )

    for projection in args.projection or ("mlp_down", "mlp_gate_up"):
        n, k = PROJECTIONS[projection]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        expected_for = reference_for(dense.float())
        del dense
        for m in args.m:
            shape = (m, n, k)
            a = activation(m, k, 7651).cuda()
            expected = expected_for(a)
            if selected is None:
                cfg = tuned(shape)
                schedules = {
                    "publish": (cfg, ()),
                    "fenced": (cfg, lesson["_decode_word_boundaries"](cfg)),
                }
            else:
                schedules = {
                    name: (fused.Config(**entry["config"]), tuple(entry["bounds"]))
                    for name, entry in selected[shape].items()
                }

            launches, outputs = {}, {}
            for name, (cfg, bounds) in schedules.items():
                label = f"{projection}_m{m}_{name}"
                out = torch.empty_like(expected)
                launches[label] = partial(
                    fused.matmul_mxfp4_w4a16,
                    a,
                    packed,
                    scales,
                    out=out,
                    config=cfg,
                    decode_word_boundaries=bounds,
                    fence_decodes=bool(bounds),
                )
                outputs[label] = out
                for _ in range(3):
                    launches[label]()
                torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
            torch.cuda.synchronize()

            rng = random.Random(7651)
            profiler_control(roctx, True)
            try:
                for _ in range(args.rounds):
                    order = list(launches)
                    rng.shuffle(order)
                    for label in order:
                        roctx.roctxRangePushA(label.encode())
                        try:
                            launches[label]()
                            torch.cuda.synchronize()
                        finally:
                            roctx.roctxRangePop()
            finally:
                profiler_control(roctx, False)
            for out in outputs.values():
                torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
            print(projection, shape, list(schedules), flush=True)


if __name__ == "__main__":
    main()
