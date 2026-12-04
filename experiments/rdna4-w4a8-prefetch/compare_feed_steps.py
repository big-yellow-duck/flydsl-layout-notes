"""Compare lessons 06–12 at identical tile geometry on prepared MXFP4 weights."""

import argparse
import json
import runpy
import subprocess
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

BASE = (
    Path(__file__).resolve().parents[2]
    / "lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8"
)


def main():
    bench = runpy.run_path(str(BASE / "06-repacked-weights/compare_pr1374.py"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projection", choices=bench["PROJECTIONS"], required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--flydsl-src", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=31)
    args = p.parse_args()
    head = subprocess.check_output(
        ["git", "-C", str(args.flydsl_src), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != bench["PR_HEAD"]:
        p.error("use the pinned FlyDSL PR 1374 checkout")
    sys.path.insert(0, str(args.flydsl_src.resolve()))
    perf = runpy.run_path(str(args.flydsl_src / "tests/perf/bench_rdna4_mxfp4.py"))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    packed, scales, hashes = bench["load_weights"](args.weights, args.projection)
    six = bench["LESSON"]
    prepared = six["repack_mxfp4_weights"](packed, scales)
    lessons = {}
    for name in (
        "07-wmma-lane-weights",
        "08-split-nibble-decode",
        "09-fragment-lds",
        "10-folded-scales",
        "11-register-magnitudes",
        "12-panel-waves",
    ):
        module = runpy.run_path(str(BASE / name / "solution.py"))
        lessons[name] = module, module["prepare_lane_weights"](packed, scales)

    n, k = bench["PROJECTIONS"][args.projection]
    cols = torch.linspace(0, n - 1, 64, device="cuda").long()
    dense = bench["decode_rows"](packed[cols], scales[cols])
    flush = torch.ones(256 * 1024**2, device="cuda", dtype=torch.uint8)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "weights": hashes,
        "seed": 8519,
        "rounds": args.rounds,
        "benchmark_revision": head,
        "flydsl": bench["version"]("flydsl"),
        "cases": [],
    }
    for m in (1, 16, 64, 256, 1024):
        shape = m, n, k
        cfg = six["_r9700_configs"]()[shape]
        x = torch.randn(
            (m, k),
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(8519),
        ).to(torch.float8_e4m3fn)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        launches = {
            "06-word-major": partial(
                six["matmul_mxfp4_repacked"], x, prepared, out=out, config=cfg
            )
        }
        reference = launches["06-word-major"]().clone()
        folded_reference = None
        configs = {"06-word-major": asdict(cfg)}
        for name, (module, weights) in lessons.items():
            step = int(name[:2])
            fields = asdict(cfg)
            if step >= 9:
                fields["b_lds_layout"] = "fragment"
            if step == 12:
                fields["panel_waves"] = True
            configs[name] = fields
            launches[name] = partial(
                module["matmul_mxfp4_lanes"],
                x,
                weights,
                out=out,
                config=module["Config"](**fields),
            )
            result = launches[name]()
            if step >= 10:
                assert weights.folded
                if folded_reference is None:
                    folded_reference = result.clone()
            same_arithmetic = folded_reference if step >= 10 else reference
            assert torch.equal(
                result.view(torch.int16), same_arithmetic.view(torch.int16)
            ), (name, shape)
        errors = bench["full_output_errors"](
            x, packed, scales, reference, folded_reference
        )
        expected = (x.float() @ dense.T).bfloat16().float()
        samples = bench["paired"](
            launches,
            dict.fromkeys(launches, expected),
            x,
            cols,
            out,
            flush,
            torch.ones(m, device="cuda"),
            perf,
            args.rounds,
            8519,
        )
        report["cases"].append(
            {
                "shape": shape,
                "configs": configs,
                "full_output_relative_rms": {
                    "grouped": errors["lesson_vs_checkpoint"],
                    "folded": errors["pr_vs_checkpoint"],
                },
                "us": samples,
            }
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(shape, flush=True)
        for module in [six, *(module for module, _ in lessons.values())]:
            module["_workspace_for"].cache_clear()


if __name__ == "__main__":
    main()
