"""Compare complete static local-attention graphs at Inkling 2 Mini shapes."""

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
    load_source,
    map_decode_slots,
    measure_graphs,
)

HEADS, KV_HEADS, DIM, WINDOW, CONV_CHANNELS = 24, 8, 128, 1024, 1024
DRAFT_REVISION = "8b697355500852070af5d64ae3b87b14d9bffdbb"


def _load_draft(path):
    prefix = "vllm.models.inkling2.amd.ops"
    load_source(f"{prefix}.norm", path / "norm.py")
    conv = load_source(f"{prefix}.sconv", path / "sconv.py")
    attention = load_source(f"{prefix}.attention", path / "attention.py")
    return conv, attention


def _draft_launch(modules, args, output, splits):
    convolution, attention = modules
    (
        q,
        r,
        k,
        v,
        q_scale,
        r_scale,
        kw,
        vw,
        conv,
        conv_table,
        keys,
        values,
        table,
        live,
        gate,
        sinks,
        rel,
    ) = args
    batch = q.shape[0]
    seq_idx = torch.arange(batch, device=q.device, dtype=torch.int32)
    starts = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    page_size = keys.shape[1]
    pos = torch.empty_like(live)
    conv_slots = live.new_empty((batch,), dtype=torch.int64)
    kv_slots = torch.empty_like(conv_slots)
    clipped_q = torch.empty_like(q)
    relative_logits = q.new_empty((batch + 128, HEADS, WINDOW + 256))
    k_2d, v_2d, gate_2d, output_2d = (
        tensor.flatten(1) for tensor in (k, v, gate, output)
    )

    def launch():
        map_decode_slots(
            live,
            table,
            page_size,
            kv_slots,
            convolution=(pos, conv_table, conv_slots, 4),
        )
        shifted = convolution.shift_rel_proj(rel, is_local=True)
        convolution.attention_prologue(
            q,
            r,
            k_2d,
            v_2d,
            q_scale,
            r_scale,
            None,
            shifted,
            kw,
            vw,
            None,
            None,
            conv,
            pos,
            conv_table,
            seq_idx,
            conv_slots,
            seq_idx,
            keys,
            values,
            kv_slots,
            clipped_q,
            relative_logits,
            starts,
            live,
            clip_threshold=22.627416997969522,
            rel_threshold=8.0,
            norm_eps=1e-6,
        )
        attention.rel_decode_attention(
            clipped_q,
            keys,
            values,
            relative_logits,
            gate_2d,
            sinks,
            output_2d,
            block_table=table,
            cache_seqlens=live,
            cu_seqlens_q=starts,
            max_query_len=1,
            num_actual_tokens=batch,
            softmax_scale=DIM**-0.5,
            is_local=True,
            num_splits=splits,
        )
        return output

    return launch


def _check(actual, args, expected):
    torch.testing.assert_close(actual, expected[0], rtol=0.034, atol=0.004)
    torch.testing.assert_close(args[8], expected[1], rtol=0, atol=0)
    for cache, correct in zip((args[10], args[11]), expected[2:]):
        torch.testing.assert_close(cache, correct, rtol=0.012, atol=0.003)


def run_case(lesson, draft, case, options):
    batch, context = (int(value) for value in case.split(":"))
    if batch <= 0 or context < 32:
        raise ValueError("case requires a positive batch and at least 32 tokens")
    lengths = [context - (index * 7) % 29 for index in range(batch)]
    input_data = lesson._fixtures(
        lengths,
        HEADS,
        KV_HEADS,
        DIM,
        options.page_size,
        extent=WINDOW,
        conv_channels=CONV_CHANNELS,
        cache_window=WINDOW,
        seed=options.seed,
    )
    expected = lesson._reference(*input_data, window=WINDOW)
    if options.config:
        configs = [
            lesson.InklingConfig(pages, keep, WINDOW, *layout)
            for pages, keep, *layout in (
                [int(field) for field in value.split(":")] for value in options.config
            )
        ]
    elif options.sweep:
        configs = [
            lesson.InklingConfig(pages, keep, WINDOW)
            for pages, keep in product((1, 2, 4, 8, 16, 32), (False, True))
        ]
    else:
        configs = [
            lesson._default_inkling_config(
                batch, HEADS, KV_HEADS, DIM, options.page_size
            )
        ]
    variants = {}
    for config in configs:
        name = f"flydsl-inline-p{config.pages_per_split}-q{int(config.keep_query)}-v{int(config.transpose_value)}-m{config.merge_lanes}"
        if config.clamp_loads:
            name += "-clamped"
        if config.stage_key:
            name += "-lds-key"
        variants[name] = lambda args, out, config=config: (
            lambda: lesson.inkling_relative_decode(*args, out=out, config=config)
        )
    if draft:
        auto = draft[1].plan_decode_attention(True, batch, 1, HEADS, KV_HEADS, WINDOW)
        splits_to_test = sorted({auto, *options.draft_splits})
        if options.sweep:
            splits_to_test = sorted({*splits_to_test, 2, 4, 8, 16})
        for splits in splits_to_test:
            name = f"draft-rdna-s{splits}"
            if splits == auto:
                name += "-auto"
            variants[name] = lambda args, out, splits=splits: _draft_launch(
                draft, args, out, splits
            )

    graphs, captures = {}, []
    for name, factory in variants.items():
        args = list(input_data)
        for cache in (8, 10, 11):
            args[cache] = args[cache].clone()
        output = torch.empty_like(expected[0])
        launch = factory(args, output)
        _check(launch(), args, expected)
        graphs[name] = graph_for(launch, options.nodes)
        captures.append(launch)
        print(f"{case} ready {name}", file=sys.stderr, flush=True)
    return measure_graphs(
        graphs,
        nodes=options.nodes,
        rounds=options.rounds,
        replays=options.replays,
        seed=options.seed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs="+", default=["1:512", "1:1024", "1:8193", "8:8193", "16:8193"]
    )
    parser.add_argument(
        "--draft-dir",
        type=Path,
        help="pinned PR #70848 AMD norm, sconv, and attention modules",
    )
    parser.add_argument("--external-site", type=Path)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--config",
        nargs="+",
        help="pages, keep Q, transpose V, merge lanes, clamp loads, stage K, e.g. 4:1:1:4:0:0",
    )
    parser.add_argument("--draft-splits", type=int, nargs="*", default=[])
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1704)
    options = parser.parse_args()
    if min(options.nodes, options.rounds, options.replays) <= 0:
        parser.error("timing parameters must be positive")
    if options.external_site:
        site.addsitedir(str(options.external_site))
    lesson = load_lesson("05-inkling-relative-bias")
    draft = _load_draft(options.draft_dir) if options.draft_dir else None
    report = device_info()
    report.update(
        model="Inkling 2 Mini local layer",
        query_heads=HEADS,
        kv_heads=KV_HEADS,
        head_dim=DIM,
    )
    report.update(
        window=WINDOW,
        draft_revision=DRAFT_REVISION if draft else None,
        draft_preparation="slot lookup and weight shift in graph" if draft else None,
        seed=options.seed,
    )
    report.update(
        page_size=options.page_size,
        nodes=options.nodes,
        rounds=options.rounds,
        replays=options.replays,
    )
    report["cases"] = {
        case: run_case(lesson, draft, case, options) for case in options.case
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
