"""Paired graph replay of the archived selector and the current vLLM checkout."""

import argparse
import gzip
import json
import random
from dataclasses import asdict
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from catalog import HERE, PROJECTIONS, TOKENS
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import NvFp4GemmConfig


def check_panel_order(l, a, s, actual, previous):
    from previous.wmma import packed_wmma

    m, n = actual.shape
    k = a.shape[1]
    # Give the old kernel the exact stage order of the interleaved waves.
    assert previous.stage_k % 64 == 0 and previous.split_k == 1
    panels = torch.arange(k // 64, device=a.device)
    order = panels.reshape(-1, previous.workgroup_split_k, previous.stage_k // 64)
    order = order.transpose(0, 1).flatten()
    permuted = a.view(torch.uint8).reshape(m, -1, 64).index_select(1, order)
    check = torch.empty_like(actual)
    packed_wmma(
        permuted.view(b.FP8).reshape(m, k),
        l.weight.index_select(1, order),
        l.weight_scale.index_select(1, order),
        l.weight_global_scale.reshape(1),
        s.flatten(),
        check,
        previous,
    )
    assert torch.equal(check, actual), (m, n, k)


def compare(
    kernel,
    layers,
    cols,
    ref,
    seed,
    m,
    n,
    k,
    before,
    activation,
    refine,
    pre_split=False,
    decode=False,
    retile=False,
    prepared=False,
    scales=False,
    geometry=False,
    striped=False,
    reverse_tuned=False,
    interleave=False,
):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    after = b.select_schedule(m, n, k)
    x = [torch.randn(m, k, device="cuda", dtype=b.BF16) for _ in range(2)]
    qs = [b.ops.scaled_fp8_quant(a, use_per_token_if_dynamic=True) for a in x]
    cases = ["before_core", "after_core", "before_layer", "after_layer"]
    wmma = b.packed_wmma
    if refine:
        from previous import config as control
        from previous.activation import quantize_or_dot
        from previous.config import select_activation as previous_activation
        from previous.config import select_schedule
        from previous.wmma import packed_wmma

        wmma = packed_wmma
        if decode or retile:
            from draft.wmma import packed_wmma as wmma
        previous = select_schedule(m, n, k)
        previous_width, previous_columns = previous_activation(m, n, k)
        previous_rows = (
            control.overlap_rows(m, n, k) if hasattr(control, "overlap_rows") else 0
        )
        previous_count = 0
        if not previous_columns and hasattr(control, "activation_counter_count"):
            previous_count = control.activation_counter_count(
                previous, m, n, k, previous_width
            )
    if activation:
        from vllm.model_executor.kernels.linear.nvfp4.rdna4 import (
            config as activation_config,
        )

        width, columns = activation_config.select_activation(m, n, k)
        streaming = hasattr(
            activation_config, "stream_activation"
        ) and activation_config.stream_activation(m, n, k)
        clears = (
            not columns
            and hasattr(activation_config, "activation_counter_count")
            and bool(activation_config.activation_counter_count(after, m, n, k, width))
        )
        paired = hasattr(
            activation_config, "pair_partials"
        ) and activation_config.pair_partials(m, columns)
        if refine:
            same_schedule = asdict(previous) == asdict(after) and (width, columns) == (
                previous_width,
                previous_columns,
            )
            if interleave:
                assert same_schedule
                same_schedule = bool(
                    columns
                ) or not activation_config.interleave_local_k(n, k, after)
            elif striped:
                assert same_schedule
                same_schedule = not (after.split_k == 2 and after.group_tile_m == 64)
            elif geometry:
                # K2048 uses the same eight reduction waves at either width.
                # M=3 switches from dot to WMMA and changes summation order.
                if asdict(previous) != asdict(after):
                    assert not columns and not previous_columns
                    assert previous.split_k == after.split_k == 1
                    assert previous.workgroup_split_k == after.workgroup_split_k == 1
                same_schedule = not (m == 3 and k == 2048 and columns == 64)
            elif retile:
                assert (width, columns) == (previous_width, previous_columns)
                # Changing tile geometry alone preserves the K summation order.
                same_schedule = (
                    same_schedule
                    or bool(columns)
                    or (
                        previous.split_k == after.split_k == 1
                        and previous.workgroup_split_k == after.workgroup_split_k == 1
                    )
                )
            if decode:
                # Dot distributes K across lanes differently. Conversion-only
                # changes must still preserve the WMMA output bit for bit.
                assert asdict(previous) == asdict(after)
                same_schedule = (scales and same_schedule) or (
                    not columns and not previous_columns
                )
        middle = "previous" if refine else "wmma"
        cases = ["before_layer", middle + "_layer", "after_layer"]
    if prepared:
        assert activation
        if columns:
            # Fused projections have no separate prepared-input WMMA dispatch.
            return None
        cases = ["after_core", "after_layer"]
    if pre_split and not columns:
        from refined.activation import quantize_or_dot as prior_quantize
        from refined.config import select_schedule as prior_schedule
        from refined.wmma import packed_wmma as prior_wmma

        prior = prior_schedule(m, n, k)
        if (
            after.split_k > 1
            or after.workgroup_split_k > 1
            or asdict(prior) != asdict(after)
        ):
            cases.insert(-1, "refined_layer")
    graphs = {}
    ys = {}
    if reverse_tuned:
        assert retile and len(cases) == 3
        cases[1:] = reversed(cases[1:])
    for case in cases:
        layer = case.endswith("layer")
        cfg = before if case.startswith("before") else after
        if case == "previous_layer":
            cfg = previous
        dest = torch.empty(m, n, device="cuda", dtype=b.BF16)

        def run(i, case=case, cfg=cfg, dest=dest, layer=layer):
            l = layers[i]
            if activation and case == "after_layer":
                return kernel.apply_weights(l, x[i % 2])
            if case == "refined_layer":
                out = torch.empty_like(dest)
                factor = l.weight_global_scale.reshape(1)
                a, s = prior_quantize(
                    x[i % 2], l.weight, l.weight_scale, factor, out, width, columns
                )
                prior_wmma(a, l.weight, l.weight_scale, factor, s, out, prior)
                return out
            extra = ()
            if case == "previous_layer":
                out = torch.empty_like(dest)
                if previous_rows:
                    from previous.activation import overlap_prefill

                    overlap_prefill(
                        x[i % 2],
                        l.weight,
                        l.weight_scale,
                        l.weight_global_scale.reshape(1),
                        out,
                        cfg,
                        previous_rows,
                    )
                    return out
                if previous_count:
                    extra = (out.new_empty(previous_count, dtype=torch.int32),)
                prepared = quantize_or_dot(
                    x[i % 2],
                    l.weight,
                    l.weight_scale,
                    l.weight_global_scale.reshape(1),
                    out,
                    previous_width,
                    previous_columns,
                    *extra,
                )
                if prepared is None:
                    return out
                a, s = prepared
            elif layer:
                a, s = b.ops.scaled_fp8_quant(x[i % 2], use_per_token_if_dynamic=True)
                out = torch.empty_like(dest)
            else:
                a, s = qs[i % 2]
                out = dest
            multiply = packed_wmma if case == "previous_layer" else wmma
            multiply(
                a,
                l.weight,
                l.weight_scale,
                l.weight_global_scale.reshape(1),
                s.flatten(),
                out,
                cfg,
                *extra,
            )
            return out

        for _ in range(3):
            run(0)
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        for i in range(len(layers)):
            y = run(i)
        g.capture_end()
        g.replay()
        graphs[case] = g
        ys[case] = y

    rows = b.indices(m)
    a, s = qs[1]
    expected = (a.view(torch.uint8)[rows].view(b.FP8).float() @ ref.T) * s.reshape(
        m, 1
    )[rows]
    if interleave and not same_schedule:
        check_panel_order(layers[-1], a, s, ys["after_layer"], previous)
    errors = {}
    if "refined_layer" in ys and asdict(prior) == asdict(after):
        assert torch.equal(ys["refined_layer"], ys["after_layer"]), (m, n, k)
    for side in (c.removesuffix("_layer") for c in cases if c.endswith("_layer")):
        out = ys[side + "_layer"]
        assert torch.isfinite(out).all()
        if prepared or not activation:
            assert torch.equal(ys[side + "_core"], out)
        elif side == "after" and (same_schedule if refine else not columns):
            assert torch.equal(ys[middle + "_layer"], out), (m, n, k)
        err = (
            (out[rows[:, None], cols].float() - expected).norm()
            / expected.norm().clamp_min(1e-20)
        ).item()
        assert err < 0.005, (m, n, k, err)
        errors[side] = err
    times = {c: [] for c in cases}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    repeats = 3 if m <= 128 else 1
    for r in range(16):
        rng.shuffle(cases)
        for c in cases:
            g = graphs[c]
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            end.synchronize()
            if r >= 3:
                times[c].append(
                    start.elapsed_time(end) * 1000 / (repeats * len(layers))
                )
    print(m, n, k, *[round(median(times[c]), 3) for c in times], flush=True)
    return dict(
        m=m,
        n=n,
        k=k,
        seed=seed,
        rotation=len(layers),
        config=asdict(after),
        relative_l2=errors,
        **(
            {
                "width": width,
                "columns": columns,
                "stream_input": streaming,
                "clears": clears,
                "paired": paired,
                "overlap_rows": (
                    activation_config.overlap_rows(m, n, k)
                    if hasattr(activation_config, "overlap_rows")
                    else 0
                ),
            }
            if activation
            else {}
        ),
        **({"interleaved": not same_schedule} if interleave else {}),
        **times,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument(
        "--activation",
        action="store_true",
        help="Time three full layers including activation dispatch",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Compare against the previous activation dispatch via the previous package",
    )
    parser.add_argument(
        "--pre-split",
        action="store_true",
        help="Include the refined package as a fourth control on split-K and retiled shapes",
    )
    parser.add_argument(
        "--decode",
        action="store_true",
        help="Compare dot layouts using the draft and previous packages",
    )
    parser.add_argument(
        "--retile",
        action="store_true",
        help="Compare WMMA schedules with the same activation selector",
    )
    parser.add_argument(
        "--prepared",
        action="store_true",
        help="Compare the current layer and its prepared FP8 core at M=32, 64 and 128",
    )
    parser.add_argument(
        "--scales",
        "--tiles",
        action="store_true",
        help="Require bitwise agreement for unchanged schedules and conversion-only changes",
    )
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="Compare changes to WMMA tile geometry on both paths",
    )
    parser.add_argument(
        "--striped",
        action="store_true",
        help="Compare two K partitions with alternating versus consecutive stages",
    )
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="Check workgroup split-K against reordered FP8 and NVFP4 panels",
    )
    args = parser.parse_args()
    modes = (args.geometry, args.striped, args.interleave)
    if any(modes):
        if args.retile or sum(modes) > 1:
            parser.error("select one comparison")
        args.retile = True
    if args.scales:
        if args.decode:
            parser.error("select one comparison")
        args.decode = True
    if args.prepared:
        if any(
            (args.activation, args.refine, args.pre_split, args.decode, args.retile)
        ):
            parser.error("the prepared-input comparison runs on its own")
        args.activation = True
    if args.decode and args.retile:
        parser.error("select one comparison")
    if args.decode or args.retile:
        if args.pre_split or args.refine or args.activation:
            parser.error("the three-way comparison runs on its own")
        args.refine = True
    if args.pre_split and not args.refine:
        parser.error("--pre-split requires --refine")
    data = json.loads(
        gzip.decompress((HERE / "gfx1201-vllm-initial.json.gz").read_bytes())
    )
    configs = {
        (r["m"], r["n"], r["k"]): NvFp4GemmConfig(**r["config"]) for r in data["rows"]
    }
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    args.output.mkdir(exist_ok=True, parents=True)
    prefix = "prepared" if args.prepared else "pair"
    path = args.output / f"{prefix}-{args.index}.jsonl"
    with torch.cuda.stream(torch.cuda.Stream()), path.open("w") as f:
        for j, (n, k) in enumerate(PROJECTIONS):
            if j % args.total != args.index:
                continue
            seed = 494683 + j
            torch.manual_seed(seed)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in (32, 64, 128) if args.prepared else TOKENS:
                row = compare(
                    kernel,
                    layers,
                    cols,
                    ref,
                    seed + 100 * m,
                    m,
                    n,
                    k,
                    configs[m, n, k],
                    args.activation or args.refine,
                    args.refine,
                    args.pre_split,
                    args.decode,
                    args.retile,
                    args.prepared,
                    args.scales,
                    args.geometry,
                    args.striped,
                    interleave=args.interleave,
                )
                if row is not None:
                    print(json.dumps(dict(row, shard=args.index)), file=f, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
