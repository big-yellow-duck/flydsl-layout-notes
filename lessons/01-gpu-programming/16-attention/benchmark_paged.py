"""Time Qwen3.8-27B BF16 paged GQA from append through the gated output."""

import argparse
import json
import site
import sys
from itertools import product
from pathlib import Path

import flydsl.compiler  # noqa: F401 -- load the selected compiler before external packages
import torch
from bench_utils import (
    device_info,
    graph_for,
    load_lesson,
    map_decode_slots,
    measure_graphs,
)

HEADS, KV_HEADS, DIM = 24, 4, 256


def _load_external():
    from aiter.ops.triton.attention.pa_decode import paged_attention_decode
    from aiter.ops.triton.attention.unified_attention import unified_attention
    from vllm import _custom_ops as ops
    from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
    from vllm.v1.attention.ops.segmented_attention import segmented_attention

    return (
        ops.reshape_and_cache_flash,
        unified_attention,
        paged_attention_decode,
        segmented_attention,
        fused_sigmoid_gate_mul,
    )


def run_case(case, options):
    batch, context = (int(value) for value in case.split(":"))
    if batch <= 0 or context < 32:
        raise ValueError("case requires a positive batch and at least 32 tokens")
    reference = load_lesson("02-paged-gqa-decode")
    wmma = load_lesson("04-wmma-paged-decode")
    lengths = [context - (index * 3) % 29 for index in range(batch)]
    q, initial_k, initial_v, table, live, gate = reference._fixtures(
        lengths,
        HEADS,
        KV_HEADS,
        DIM,
        options.page_size,
        seed=options.seed,
        poison_tail=options.poison_tail,
    )
    rows = torch.arange(batch, device=q.device)
    positions = live - 1
    pages = table[rows, positions // options.page_size].long()
    offsets = (positions % options.page_size).long()
    slots = torch.empty(batch, device=q.device, dtype=torch.int64)
    starts = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    rng = torch.Generator(device=q.device).manual_seed(options.seed + 1)
    new_k = torch.randn(
        (batch, KV_HEADS, DIM), dtype=q.dtype, device=q.device, generator=rng
    )
    new_v = torch.randn(
        (batch, KV_HEADS, DIM), dtype=q.dtype, device=q.device, generator=rng
    )
    expected_k, expected_v = initial_k.clone(), initial_v.clone()
    expected_k[pages, offsets], expected_v[pages, offsets] = new_k, new_v
    expected = reference._reference(q, expected_k, expected_v, table, live, gate)
    scale = torch.ones((), device=q.device)

    native_append = unified = aiter_paged = segmented = gate_mul = None
    if options.external_site:
        native_append, unified, aiter_paged, segmented, gate_mul = _load_external()

    def append(keys, values):
        map_decode_slots(live, table, options.page_size, slots)
        if native_append is None:
            keys.view(-1, KV_HEADS, DIM).index_copy_(0, slots, new_k)
            values.view(-1, KV_HEADS, DIM).index_copy_(0, slots, new_v)
        else:
            native_append(new_k, new_v, keys, values, slots, "auto", scale, scale)

    configs = parse_configs(wmma, batch, context, table.shape[1], options)
    variants = {}
    for config in configs:
        name = f"flydsl-wmma-p{config.pages_per_split}-q{int(config.keep_query)}-v{int(config.transpose_value)}-m{config.merge_lanes}"
        if config.clamp_loads:
            name += "-clamped"
        if config.stage_key:
            name += "-lds-key"
        variants[name] = lambda keys, values, output, config=config: (
            wmma.wmma_paged_decode(
                q,
                keys,
                values,
                table,
                live,
                gate,
                out=output,
                config=config,
                new_k=new_k,
                new_v=new_v,
            )
        )
        if options.fuse_append:
            variants[name + "-fused-append"] = (
                lambda keys, values, output, config=config: wmma.wmma_paged_decode(
                    q,
                    keys,
                    values,
                    table,
                    live,
                    gate,
                    out=output,
                    config=config,
                    new_k=new_k,
                    new_v=new_v,
                    fuse_append=True,
                )
            )
    if options.include_simd:
        simt = load_lesson("03-split-kv-decode")
        for pages_per_split in (2, 8):
            variants[f"flydsl-simt-p{pages_per_split}"] = (
                lambda keys, values, output, width=pages_per_split: (
                    simt.split_paged_gqa(
                        q,
                        keys,
                        values,
                        table,
                        live,
                        gate,
                        out=output,
                        pages_per_split=width,
                    )
                )
            )

    if options.external_site:
        gate_2d = gate.flatten(1)
        unit_scale = torch.ones((), device="cpu")

        def aiter_unified(keys, values, output):
            unified(
                q,
                keys,
                values,
                output,
                starts,
                1,
                live,
                context,
                DIM**-0.5,
                True,
                (-1, -1),
                table,
                0.0,
                None,
                scale,
                scale,
                output_gate=gate_2d,
            )
            return output

        def vllm_segmented(keys, values, output):
            segmented(
                q,
                None,
                None,
                output,
                "auto",
                keys,
                values,
                table,
                starts,
                live,
                context,
                1,
                scale,
                scale,
                DIM**-0.5,
            )
            return gate_mul(output.flatten(1), gate_2d).view_as(q)

        def aiter_decode(keys, values, output):
            from triton.language import bfloat16

            aiter_paged(
                output,
                q,
                keys.transpose(1, 2),
                values.transpose(1, 2),
                live,
                table,
                DIM**-0.5,
                context,
                bfloat16,
                unit_scale,
                unit_scale,
            )
            return gate_mul(output.flatten(1), gate_2d).view_as(q)

        variants.update(
            {"aiter-unified": aiter_unified, "vllm-segmented": vllm_segmented}
        )
        if options.include_aiter_paged:
            variants["aiter-paged"] = aiter_decode
    segmented_configs = {}
    if options.sweep_segmented or options.segmented_config:
        from vllm.v1.attention.ops.segmented_attention import (
            run_segmented_attention,
            select_segmented_config,
        )

        def tuned_segmented(keys, values, output, config):
            run_segmented_attention(
                q,
                output,
                keys,
                values,
                table,
                starts,
                live,
                1,
                context,
                scale,
                scale,
                DIM**-0.5,
                config=config,
            )
            return gate_mul(output.flatten(1), gate_2d).view_as(q)

        if options.sweep_segmented:
            from vllm.model_executor.warmup.rocm_segmented_attn_autotune_warmup import (
                _candidate_configs,
            )

            default = select_segmented_config(
                batch, 1, context, HEADS, KV_HEADS, DIM, False
            )
            candidates = _candidate_configs(default, batch, 1, HEADS, DIM, context)
        else:
            candidates = [json.loads(options.segmented_config.read_text())[case]]
        for index, config in enumerate(candidates):
            name = f"vllm-segmented-candidate-{index}"
            segmented_configs[name] = config
            variants[name] = lambda keys, values, output, config=config: (
                tuned_segmented(keys, values, output, config)
            )

    graphs, graph_inputs = {}, []
    # The caches can be shared because every replay writes the same unique rows.
    keys, values = initial_k.clone(), initial_v.clone()
    for name, operation in variants.items():
        output = torch.empty_like(q)
        graph_inputs.append(output)
        appends = name.startswith("flydsl-wmma-")

        def launch(operation=operation, output=output, appends=appends):
            if not appends:
                append(keys, values)
            return operation(keys, values, output)

        keys[pages, offsets] = initial_k[pages, offsets]
        values[pages, offsets] = initial_v[pages, offsets]
        actual = launch()
        torch.testing.assert_close(actual, expected, rtol=0.024, atol=0.003)
        torch.testing.assert_close(keys[pages, offsets], new_k, rtol=0, atol=0)
        torch.testing.assert_close(values[pages, offsets], new_v, rtol=0, atol=0)
        graphs[name] = graph_for(launch, options.nodes)
        print(f"{case} ready {name}", file=sys.stderr, flush=True)
    results = measure_graphs(
        graphs,
        nodes=options.nodes,
        rounds=options.rounds,
        replays=options.replays,
        seed=options.seed,
    )
    for name, config in segmented_configs.items():
        results[name]["config"] = config
    return results


def parse_configs(wmma, batch, context, max_pages, options):
    if options.config:
        return [
            wmma.PagedWMMAConfig(*(int(field) for field in value.split(":")))
            for value in options.config
        ]
    if options.sweep:
        pages = [
            width
            for width in (1, 2, 4, 8, 16, 32, 64)
            if width <= context // options.page_size
        ]
        return [
            wmma.PagedWMMAConfig(width, keep)
            for width, keep in product(pages, (False, True))
        ]
    return [
        wmma._default_paged_config(
            batch, HEADS, KV_HEADS, DIM, options.page_size, max_pages
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs="+", default=["1:1024", "1:8192", "1:32768", "8:1024", "8:8192"]
    )
    parser.add_argument("--external-site", type=Path)
    parser.add_argument("--include-simd", action="store_true")
    parser.add_argument("--include-aiter-paged", action="store_true")
    segmented_control = parser.add_mutually_exclusive_group()
    segmented_control.add_argument("--sweep-segmented", action="store_true")
    segmented_control.add_argument("--segmented-config", type=Path)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--fuse-append",
        action="store_true",
        help="compare cache writes inside attention",
    )
    parser.add_argument(
        "--config",
        nargs="+",
        help="pages, keep Q, transpose V, merge lanes, clamp loads, stage K, e.g. 4:1:1:4:0:0",
    )
    parser.add_argument(
        "--poison-tail", action="store_true", help="fill unused page rows with NaNs"
    )
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1704)
    options = parser.parse_args()
    if min(options.nodes, options.rounds, options.replays) <= 0:
        parser.error("timing parameters must be positive")
    if (
        options.include_aiter_paged
        or options.sweep_segmented
        or options.segmented_config
    ) and not options.external_site:
        parser.error("external benchmark variants require --external-site")
    if options.external_site:
        site.addsitedir(str(options.external_site))
    report = device_info()
    report.update(
        model="Qwen3.8-27B full attention",
        query_heads=HEADS,
        kv_heads=KV_HEADS,
        head_dim=DIM,
    )
    report.update(
        seed=options.seed,
        page_size=options.page_size,
        poison_tail=options.poison_tail,
        append_preparation="slot lookup in graph",
        nodes=options.nodes,
        rounds=options.rounds,
        replays=options.replays,
    )
    report["cases"] = {case: run_case(case, options) for case in options.case}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
