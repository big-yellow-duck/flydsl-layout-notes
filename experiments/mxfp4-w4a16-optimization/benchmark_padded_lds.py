"""Profile and time the MXFP4 LDS layouts with the lesson 04 schedules."""

import argparse
import ctypes
import hashlib
import json
import runpy
from dataclasses import asdict, dataclass, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from benchmark_qwen38_vllm import LESSON, PROJECTIONS, activation, inputs, reference_for
from profile_lesson04_lds import profile, profiler_control

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "results/lesson04-lds-gfx1151.json"
PADDED_RESULTS = HERE / "results/padded-lds-gfx1151.json"
GRAPH_BENCH = LESSON.parents[2] / "benchmark.py"
SCREEN_SEED = 9311
VERIFY_SEEDS = (9321, 9322, 9323, 9324)
CALLS, BATCHES, REPLAYS = 2, 5, 2


fused = SimpleNamespace(**runpy.run_path(str(LESSON)))


@dataclass(frozen=True)
class ArchivedConfig(fused.Config):
    """Replay the original A padding and the K32 lane-permuted control."""

    lds_layout: str = "original"
    b_lds_padding: int = 8

    @classmethod
    def from_record(cls, record):
        """Read the layout flags in the saved timing and profiler data."""
        fields = dict(record)
        padding = fields.get("b_lds_padding", 0)
        permuted = fields.pop("permute_lds_store_lanes", False)
        if "lds_layout" not in fields:
            fields.pop("b_lds_padding", None)
            if padding == 8 and permuted == (fields.get("stage_k", cls.stage_k) == 32):
                fields["lds_layout"] = "padded"
            elif padding == 0 and not permuted:
                fields["lds_layout"] = "original"
            else:
                raise ValueError("Unrecognized LDS layout in the saved schedule")
        return cls(**fields)

    @property
    def resolved_lds_layout(self):
        if self.lds_layout != "auto":
            return self.lds_layout
        extra_bytes = 2 * self.wave_groups * self.group_tile_n * self.b_lds_padding
        if self.stage_k in (32, 64) and super().lds_bytes + extra_bytes <= 65536:
            return "swizzled"
        return "original"

    @property
    def lds_bytes(self):
        if self.resolved_lds_layout == "original":
            return super().lds_bytes
        return (
            super().lds_bytes
            + 2 * self.wave_groups * self.group_tile_n * self.b_lds_padding
        )

    @property
    def _lds_plan(self):
        layout = self.resolved_lds_layout
        if layout == "original":
            return ()
        swap_rows = layout == "swizzled" and self.stage_k == 32

        def rows(count, stride):
            if swap_rows:
                return (
                    (2, 2, 2, count // 8),
                    (4 * stride, 2 * stride, stride, 8 * stride),
                    stride,
                )
            return count, stride, stride

        lane_map = ()
        if layout == "padded" and self.stage_k == 32:
            lane_map = (
                lambda lane: (lane & ~20) | ((lane & 4) << 2) | ((lane & 16) >> 2),
            )
        return (
            rows(self.group_tile_m, self.stage_k + 8),
            rows(self.group_tile_n, self.stage_k + self.b_lds_padding),
            128 if swap_rows else 16,
            lane_map,
        )


def measure(bench, launch, options, packed, scales, a, expected, seed, batches):
    storage = torch.full((expected.numel() + 16,), -99, dtype=a.dtype, device=a.device)
    out = storage[:-16].view_as(expected)
    owner, graphs, events = {}, {}, {}
    for name, cfg in options.items():
        if cfg in owner:
            continue
        owner[cfg] = name
        events[name] = bench["graph_timing_events"]()
        graphs[name] = bench["capture"](
            partial(launch, a, packed, scales, out=out, config=cfg),
            partial(packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            CALLS,
            events=events[name],
        )
    _, samples, order = bench["measure"](
        graphs, CALLS, batches, REPLAYS, seed, events=events
    )
    return {
        "seed": seed,
        "samples_ms": {name: samples[owner[cfg]] for name, cfg in options.items()},
        "batch_order": order,
    }


def time_case(
    bench,
    lesson,
    packed,
    scales,
    expected_for,
    shape,
    baseline,
    layouts,
    selected_padded,
):
    def replay(options, seed, batches):
        m, _, k = shape
        a = activation(m, k, seed).cuda()
        result = measure(
            bench,
            lesson.matmul_mxfp4_w4a16,
            options,
            packed,
            scales,
            a,
            expected_for(a),
            seed,
            batches,
        )
        lesson._workspace_for.cache_clear()
        return result

    if selected_padded is None:
        screen = replay(layouts, SCREEN_SEED, 3)
        selected = min(layouts, key=lambda name: median(screen["samples_ms"][name]))
        data = {"screen": screen, "selected": selected}
        verification_options = {
            "lesson04": baseline,
            "padded_matched": layouts["matched"],
            "padded_selected": layouts[selected],
        }
        pairs = {"padded_matched": "lesson04", "padded_selected": "lesson04"}
    else:
        verification_options = {
            "padded_matched": baseline,
            "default_matched": layouts["matched"],
            "padded_selected": selected_padded,
            "default_selected": replace(selected_padded, lds_layout="auto"),
        }
        pairs = {
            "default_matched": "padded_matched",
            "default_selected": "padded_selected",
        }
        data = {
            "verification_options": {
                name: asdict(cfg) for name, cfg in verification_options.items()
            }
        }
    verification = [
        replay(verification_options, seed, BATCHES) for seed in VERIFY_SEEDS
    ]
    return {
        **data,
        "verification": verification,
        "median_ms": {
            name: median(median(row["samples_ms"][name]) for row in verification)
            for name in verification_options
        },
        "paired_change_pct": {
            name: [
                100
                * (
                    median(
                        x / y
                        for x, y in zip(
                            row["samples_ms"][name],
                            row["samples_ms"][control],
                            strict=True,
                        )
                    )
                    - 1
                )
                for row in verification
            ]
            for name, control in pairs.items()
        },
    }


def profile_case(roctx, lesson, packed, scales, expected_for, shape, label, options):
    m, _, k = shape
    a = activation(m, k, 9131).cuda()
    expected = expected_for(a)
    out = torch.empty_like(expected)
    owner, aliases = {}, {}
    for name, cfg in options.items():
        if cfg in owner:
            aliases[name] = owner[cfg]
            continue
        owner[cfg] = name
        print(f"{label}_{name}", flush=True)
        launch = partial(
            lesson.matmul_mxfp4_w4a16, a, packed, scales, out=out, config=cfg
        )
        launch()
        torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
        profile(roctx, f"{label}_{name}", launch, 3)
        lesson._workspace_for.cache_clear()
    return {"profile_aliases": aliases}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("profile", "time"), required=True)
    parser.add_argument(
        "--layout",
        choices=("padded", "auto"),
        default="padded",
        help="Compare layout defaults against the padded control with --layout auto",
    )
    parser.add_argument(
        "--projection", choices=("mlp_down", "mlp_gate_up"), action="append"
    )
    parser.add_argument("--m", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    roctx = None
    if args.mode == "profile":
        roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
        profiler_control(roctx, False)
        roctx.roctxRangePushA.argtypes = (ctypes.c_char_p,)
    device = torch.cuda.get_device_properties(0)
    lesson = fused
    bench = runpy.run_path(str(GRAPH_BENCH))
    prior = json.loads(BASELINE.read_bytes())
    selections = {}
    sources = (
        Path(__file__).resolve(),
        LESSON,
        GRAPH_BENCH,
        BASELINE,
    )
    if args.layout == "auto":
        sources += (PADDED_RESULTS,)
        selections = {
            tuple(case["shape"]): ArchivedConfig.from_record(
                case["configs"][case["selected"]]
            )
            for case in json.loads(PADDED_RESULTS.read_bytes())["cases"]
        }
    checkpoint = json.loads((args.weights / "manifest.json").read_bytes())
    if checkpoint["revision"] != prior["revision"]:
        raise ValueError("Weight dump revision differs from the lesson 04 sweep")
    result = {
        "gpu": device.name,
        "arch": device.gcnArchName,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "revision": checkpoint["revision"],
        "mode": args.mode,
        "layout": args.layout,
        "calls_per_graph": CALLS,
        "batches": BATCHES,
        "replays": REPLAYS,
        "source_sha256": {
            str(p.relative_to(HERE.parents[1])): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in sources
        },
        "cases": [],
    }
    for projection in args.projection or ("mlp_down", "mlp_gate_up"):
        n, k = PROJECTIONS[projection]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        expected_for = reference_for(dense.float())
        del dense
        for prior_case in prior["cases"]:
            shape = tuple(prior_case["shape"])
            m = shape[0]
            if prior_case["projection"] != projection or (args.m and m not in args.m):
                continue
            configs = {
                name: ArchivedConfig.from_record(cfg)
                for name, cfg in prior_case["configs"].items()
            }
            baseline_name = prior_case["lesson04_selected"]
            if baseline_name == "two_launch":
                baseline_name = prior_case["fastest_fused_in_timing_sweep"]
            original = configs[baseline_name]
            baseline = (
                replace(original, lds_layout="padded") if selections else original
            )
            layouts = {"matched": replace(original, lds_layout=args.layout)} | {
                name: replace(cfg, lds_layout=args.layout)
                for name, cfg in configs.items()
                if name != baseline_name
            }
            control_name = "padded_control" if selections else "lesson04"
            options = {control_name: baseline} | layouts
            data = (
                profile_case(
                    roctx,
                    lesson,
                    packed,
                    scales,
                    expected_for,
                    shape,
                    f"{projection}_m{m}",
                    options,
                )
                if roctx is not None
                else time_case(
                    bench,
                    lesson,
                    packed,
                    scales,
                    expected_for,
                    shape,
                    baseline,
                    layouts,
                    selections.get(shape),
                )
            )
            result["cases"].append(
                {
                    "projection": projection,
                    "shape": shape,
                    "baseline_name": baseline_name,
                    "configs": {name: asdict(cfg) for name, cfg in options.items()},
                    "lds_bytes": {name: cfg.lds_bytes for name, cfg in options.items()},
                }
                | data
            )
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n")
            temporary.replace(args.output)
            print(
                projection, shape, data.get("median_ms", "profile complete"), flush=True
            )
    if not result["cases"]:
        parser.error("No shapes from the lesson 04 sweep matched")


if __name__ == "__main__":
    main()
