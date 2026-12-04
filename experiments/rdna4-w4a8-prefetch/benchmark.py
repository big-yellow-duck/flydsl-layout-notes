"""Feed lane-packed weights through lesson 06's existing prefetch loop."""

import argparse
import json
import runpy
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import flydsl.expr as fx
import torch

HERE = Path(__file__).resolve().parent
BASE = (
    HERE.parents[1] / "lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8"
)
LESSON = BASE / "06-repacked-weights"
sys.path.insert(0, str(BASE / "12-panel-waves"))
from solution import prepare_lane_weights

bench = runpy.run_path(str(LESSON / "compare_pr1374.py"))
reference = bench["LESSON"]


def make_magnitude_table(device):
    # The historical LUT comparison loads two packed E5M2 words per exponent.
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cpu")
    exponents = torch.arange(-15, 14, device="cpu").float().exp2()
    return (
        (exponents[:, None] * levels).to(torch.float8_e5m2).view(torch.int32).to(device)
    )


def forward(
    kernel,
    magnitude_table,
    x,
    weights,
    scales,
    config,
    fragment,
    folded,
    use_table,
    out,
    panel_waves=False,
):
    m, k = x.shape
    n = weights.n
    stream = torch.cuda.current_stream(x.device)
    partials, counters = fx.Empty(), fx.Empty()
    if config.split_k > 1:
        workspace = reference["_workspace_for"](
            config, (m, n, k), x.device, stream, reference["_capture_id"](stream)
        )
        partials, counters = (buffer[:-16] for buffer in workspace)
    kernel(
        x,
        weights.words.view(-1),
        scales.view(-1),
        weights.base.view(-1),
        magnitude_table.view(-1),
        out,
        partials,
        counters,
        m,
        n,
        k,
        stream=fx.Stream(stream),
        GROUP_TILE_M=config.group_tile_m,
        GROUP_TILE_N=config.group_tile_n,
        STAGE_K=config.stage_k,
        WAVES_M=config.waves_per_group_m,
        WAVES_N=config.waves_per_group_n,
        WAVE_GROUPS_M=config.wave_groups_m,
        WAVE_GROUPS_N=config.wave_groups_n,
        K_UNROLL=config.k_unroll,
        RIGHT_CACHE_MODIFIER=config.right_cache_modifier,
        LEFT_CACHE_MODIFIER=config.left_cache_modifier,
        LEFT_IN_REGISTERS=config.left_in_registers,
        RIGHT_IN_REGISTERS=config.right_in_registers,
        GROUP_M=config.traversal_group_m,
        SPLIT_K=config.split_k,
        B_LDS_PLAN=config.lds_rows(config.group_tile_n),
        FEED=(folded, weights.normal_only, fragment, use_table, panel_waves),
    )
    return out


def raw_lane_scales(scales):
    n, groups = scales.shape
    padded = torch.nn.functional.pad(scales, (0, 0, 0, -n % 16), value=127)
    return padded.view(-1, 16, groups).transpose(1, 2).contiguous()


def verify(kernel):
    magnitude_table = make_magnitude_table("cuda")
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = torch.arange(16, dtype=torch.uint8).repeat(6)
    packed = (codes[::2] | codes[1::2] << 4).repeat(19, 1).cuda()
    x = torch.eye(96, device="cuda").to(torch.float8_e4m3fn)
    for scale_row in ([117, 125, 119], [99, 127, 110], [15, 255, 127]):
        scales = torch.tensor(scale_row, dtype=torch.uint8).repeat(19, 1)
        scales[1::2] = scales[1::2].flip(1)
        w = prepare_lane_weights(packed, scales.cuda())
        raw = raw_lane_scales(scales.cuda())
        dense = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        factor = (scales.float() - 127).exp2().masked_fill(scales == 255, torch.nan)
        expected = (
            torch.eye(96) @ (dense * factor.repeat_interleave(32, 1)).T
        ).bfloat16()
        for regs in (False, True):
            cfg = reference["Config"](
                group_tile_n=32,
                waves_per_group_n=1,
                stage_k=64,
                split_k=3,
                right_in_registers=regs,
            )
            for folded, table in [(False, False)] + (
                [(True, False), (True, True)] if w.folded else []
            ):
                for frag in (False,) if regs else (False, True):
                    storage = torch.full(
                        (96 * 19 + 16,), -321, dtype=torch.bfloat16, device="cuda"
                    )
                    out = storage[:-16].view(96, 19)
                    forward(
                        kernel,
                        magnitude_table,
                        x,
                        w,
                        w.scales if folded else raw,
                        cfg,
                        frag,
                        folded,
                        table,
                        out,
                    )
                    torch.testing.assert_close(
                        out.cpu(), expected, rtol=0, atol=0, equal_nan=True
                    )
                    assert (storage[-16:] == -321).all()
    # Vary each channel and cross repeated 16x16 tiles inside and between waves.
    n = 83
    codes = (torch.arange(n)[:, None] * 3 + torch.arange(96)[None, :]).byte() & 15
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).cuda()
    scales = (118 + torch.arange(n * 3).reshape(n, 3) % 7).byte()
    w = prepare_lane_weights(packed, scales.cuda())
    expected = (
        levels[(codes & 7).long()]
        * torch.where(codes < 8, 1, -1)
        * (scales.float() - 127).exp2().repeat_interleave(32, 1)
    ).T.bfloat16()
    for regs in (False, True):
        cfg = reference["Config"](
            group_tile_m=64,
            group_tile_n=64,
            waves_per_group_m=2,
            waves_per_group_n=2,
            stage_k=64,
            split_k=2,
            right_in_registers=regs,
        )
        out = torch.empty((96, n), dtype=torch.bfloat16, device="cuda")
        forward(
            kernel,
            magnitude_table,
            x,
            w,
            w.scales,
            cfg,
            not regs,
            True,
            False,
            out,
            panel_waves=True,
        )
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print("All feed checks passed.", flush=True)


def configurations(cfg, pr_cfg):
    """Keep the stage order fixed while tuning tile geometry and unrolling."""
    options = [cfg]
    if pr_cfg["engine"] == "hybrid":
        pr_tile = replace(
            cfg,
            group_tile_m=pr_cfg["tile_m"],
            group_tile_n=pr_cfg["tile_n"],
            waves_per_group_m=pr_cfg["waves_m"],
            waves_per_group_n=pr_cfg["waves_n"],
            stage_k=pr_cfg["tile_k"],
            split_k=1,
            traversal_group_m=pr_cfg["cache_group_m"],
            right_in_registers=False,
        )
        for base in (cfg, pr_tile):
            for stage, unroll in ((64, 2), (128, 2), (128, 4)):
                options.append(replace(base, stage_k=stage, k_unroll=unroll))
    else:
        for width, waves, splits in ((16, 1, 1), (32, 2, 1), (64, 4, 1), (64, 2, 4)):
            options.append(
                replace(
                    cfg,
                    group_tile_m=16,
                    group_tile_n=width,
                    waves_per_group_m=1,
                    waves_per_group_n=waves,
                    stage_k=64,
                    right_in_registers=True,
                    split_k=splits,
                    k_unroll=4,
                )
            )
    return list(dict.fromkeys(options))


def run(args, kernel):
    if args.check:
        verify(kernel)
        return
    head = subprocess.check_output(
        ["git", "-C", str(args.flydsl_src), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != bench["PR_HEAD"]:
        raise ValueError("use the pinned PR checkout")
    sys.path.insert(0, str(args.flydsl_src.resolve()))
    from kernels.gemm import rdna4_mxfp4 as pr

    perf = runpy.run_path(str(args.flydsl_src / "tests/perf/bench_rdna4_mxfp4.py"))
    packed, scales, hashes = bench["load_weights"](args.weights, args.projection)
    n, k = bench["PROJECTIONS"][args.projection]
    words = reference["repack_mxfp4_weights"](packed, scales)
    w = prepare_lane_weights(packed, scales)
    magnitude_table = make_magnitude_table(packed.device)
    raw = raw_lane_scales(scales)
    pr_w = pr.prepare_weights(packed, scales)
    assert w.folded and pr_w.mode == "e5m2"
    flush = torch.ones(256 * 1024**2, device="cuda", dtype=torch.uint8)
    cols = torch.linspace(0, n - 1, 64, device="cuda").long()
    dense = bench["decode_rows"](packed[cols], scales[cols])
    report = {
        "projection": args.projection,
        "pr_head": head,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "flydsl": bench["version"]("flydsl"),
        "hashes": hashes,
        "screen_seed": 42,
        "final_seed": 20261205,
        "rounds": args.rounds,
        "cases": [],
    }

    prior = {}
    if args.refine_from:
        previous = json.loads(args.refine_from.read_text())
        if previous["hashes"] != hashes or previous["pr_head"] != head:
            raise ValueError("prior results must use the same checkpoint and PR")
        prior = {case["shape"][0]: case for case in previous["cases"]}
        report["screen_seed"] = 43
        report["final_seed"] = 20261206

    def measure(m):
        base = reference["_r9700_configs"]()[(m, n, k)]
        pr_cfg = pr.choose_config(m, n, k, pr_w.mode, **pr.get_device_capabilities(0))
        configs = configurations(base, pr_cfg)
        xs = torch.ones(m, device="cuda")
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        def fixture(seed):
            x = torch.randn(
                (m, k),
                device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(seed),
            ).to(torch.float8_e4m3fn)
            return x, (x.float() @ dense.T).bfloat16().float()

        def launch(x, cfg, fragment, folded, table=False, panel=False):
            return partial(
                forward,
                kernel,
                magnitude_table,
                x,
                w,
                w.scales if folded else raw,
                cfg,
                fragment,
                folded,
                table,
                out,
                panel,
            )

        screen_seed, final_seed = report["screen_seed"], report["final_seed"]
        x, expected = fixture(screen_seed)
        candidates = {}
        if args.refine_from:
            previous = prior[m]
            idx, frag, table = map(int, previous["winner"].split("_"))
            settings = previous["configs"][idx].copy()
            settings.pop(
                "fp8_lut", None
            )  # Earlier sweeps serialized the fixed decoder.
            winner = reference["Config"](**settings)
            previous_feed = winner, bool(frag), bool(table)
            if winner.right_in_registers or pr_cfg["engine"] != "hybrid":
                raise ValueError("wave-layout refinement uses hybrid shapes")
            pr_tile = replace(
                winner,
                group_tile_m=pr_cfg["tile_m"],
                group_tile_n=pr_cfg["tile_n"],
                waves_per_group_m=pr_cfg["waves_m"],
                waves_per_group_n=pr_cfg["waves_n"],
                stage_k=pr_cfg["tile_k"],
                split_k=1,
                traversal_group_m=pr_cfg["cache_group_m"],
            )
            # Screen adjacent WMMA repeat ownership against the identical interleaved schedule.
            # Vary block traversal and split width to expose reuse and parallelism tradeoffs.
            alternatives = [
                winner,
                pr_tile,
                replace(pr_tile, split_k=2),
                replace(
                    pr_tile, group_tile_n=128 if pr_tile.group_tile_n == 64 else 64
                ),
                replace(
                    pr_tile,
                    group_tile_m=max(
                        16 * pr_tile.waves_per_group_m, pr_tile.group_tile_m // 2
                    ),
                ),
                replace(pr_tile, traversal_group_m=4 if m > 64 else 1, k_unroll=4),
            ]
            if m == 64 and k > n:
                # This long-K projection has relatively few output tiles at M=64.
                alternatives.extend(
                    (
                        replace(pr_tile, split_k=4),
                        replace(winner, stage_k=128, split_k=4, k_unroll=2),
                        replace(winner, group_tile_n=32, split_k=4),
                        replace(
                            winner, group_tile_m=16, waves_per_group_m=1, split_k=2
                        ),
                    )
                )
            configs = list(dict.fromkeys(alternatives))
            for i, cfg in enumerate(configs):
                for frag, table, panel in dict.fromkeys(
                    (
                        (previous_feed[1], previous_feed[2], False),
                        (previous_feed[1], previous_feed[2], True),
                        (True, pr_cfg["table_mode"] == "lut", True),
                    )
                ):
                    candidates[f"{i}_{int(frag)}_{int(table)}_{int(panel)}"] = launch(
                        x, cfg, frag, True, table, panel
                    )
        else:
            for i, cfg in enumerate(configs):
                for fragment in (False,) if cfg.right_in_registers else (False, True):
                    for table in (False, True):
                        candidates[f"{i}_{int(fragment)}_{int(table)}"] = launch(
                            x, cfg, fragment, True, table
                        )

        def paired(launches, rounds, seed):
            return bench["paired"](
                launches,
                dict.fromkeys(launches, expected),
                x,
                cols,
                out,
                flush,
                xs,
                perf,
                rounds,
                seed,
            )

        screen = paired(candidates, 5, screen_seed)
        best = min(screen, key=lambda name: bench["score"](screen[name]))
        i, frag, table, *panel = map(int, best.split("_"))
        x, expected = fixture(final_seed)
        cand = {
            "lesson06": partial(
                reference["matmul_mxfp4_repacked"], x, words, config=base, out=out
            ),
            "lane_grouped": launch(x, base, False, False),
            "lane_grouped_fragment": launch(
                x, base, not base.right_in_registers, False
            ),
            "lane_folded_fragment": launch(x, base, not base.right_in_registers, True),
            "tuned": launch(x, configs[i], bool(frag), True, bool(table), any(panel)),
            "pr": partial(pr.gemm, x, pr_w, xs, out=out),
        }
        if args.refine_from:
            prev_cfg, prev_frag, prev_table = previous_feed
            cand["previous"] = launch(x, prev_cfg, prev_frag, True, prev_table)
            cand["panel_only"] = launch(x, prev_cfg, prev_frag, True, prev_table, True)
        samples = paired(cand, args.rounds, final_seed)
        pr_out = cand["pr"]().clone()
        errors = {
            name: bench["full_output_errors"](x, packed, scales, fn(), pr_out)
            for name, fn in cand.items()
            if name != "pr"
        }
        case = {
            "shape": [m, n, k],
            "configs": [asdict(c) for c in configs],
            "pr_config": pr_cfg,
            "screen_us": screen,
            "winner": best,
            "final_us": samples,
            "full_output_errors": errors,
        }
        print(
            m,
            {key: round(statistics.median(v["hot"]), 1) for key, v in samples.items()},
            flush=True,
        )

        return case

    for m in args.m:
        report["cases"].append(measure(m))
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--refine-from",
        type=Path,
        help="Screen wave ownership on large M using the first-pass JSON",
    )
    p.add_argument("--check", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--flydsl-src", type=Path)
    p.add_argument("--projection", choices=bench["PROJECTIONS"])
    p.add_argument("--m", type=int, nargs="+", default=[64, 256, 1024, 1, 16])
    p.add_argument("--rounds", type=int, default=31)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not args.check and not all(
        (args.weights, args.projection, args.output, args.flydsl_src)
    ):
        p.error(
            "benchmarking requires --weights, --projection, --output and --flydsl-src"
        )
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "feed_kernel.py"
        subprocess.run(
            [
                "patch",
                "--fuzz=0",
                "--silent",
                "-o",
                str(target),
                str(LESSON / "solution.py"),
                str(HERE / "wmma-feed.patch"),
            ],
            check=True,
        )
        run(args, runpy.run_path(str(target))["_launch_matmul_mxfp4_repacked"])
