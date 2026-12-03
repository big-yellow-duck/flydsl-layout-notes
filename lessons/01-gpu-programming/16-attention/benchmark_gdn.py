"""Compare complete GDN decode graphs at Qwen3.8-27B projection shapes."""

import argparse
import json
import site
import sys
from itertools import product
from pathlib import Path

import flydsl.compiler  # noqa: F401 -- select the repository's pinned compiler first
import torch
from bench_utils import device_info, graph_for, load_lesson, measure_graphs

MODEL = {"key_heads": 16, "value_heads": 48, "head_dim": 128}
NORM_EPS = 1e-6


def _check(output, args, expected):
    torch.testing.assert_close(output, expected[0], rtol=0.02, atol=0.005)
    torch.testing.assert_close(args[2], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(args[3], expected[2], rtol=0.004, atol=0.0002)


def _external_launch(args, output, aiter_config):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layer_norm_fwd,
    )

    qkvz, ba, history, state, slots, weight, a_log, dt_bias, norm = args
    batch = qkvz.shape[0]
    heads, value_heads, dim = MODEL.values()
    mixed_size = (2 * heads + value_heads) * dim
    qkv, gate = qkvz.split((mixed_size, value_heads * dim), dim=1)
    b, a = ba.chunk(2, dim=1)
    core = torch.empty_like(output)
    out_view = output.view(batch, value_heads * dim)
    core_view = core.view_as(out_view)
    history_dim_first = history.transpose(1, 2)
    norm = norm.expand(value_heads, dim)

    def normalize(z):
        layer_norm_fwd(
            core_view,
            norm,
            None,
            NORM_EPS,
            z=z,
            out=out_view,
            group_size=dim,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="silu",
        )

    if aiter_config is None:
        conv_out = torch.empty_like(qkv, memory_format=torch.contiguous_format)
        recurrent_out = core.unsqueeze(1)

        def vllm_launch():
            causal_conv1d_update(
                qkv,
                history_dim_first,
                weight,
                activation="silu",
                conv_state_indices=slots,
                out=conv_out,
            )
            fused_recurrent_gated_delta_rule_packed_decode(
                conv_out,
                a,
                b,
                a_log,
                dt_bias,
                dim**-0.5,
                state,
                recurrent_out,
                slots,
                use_qk_l2norm_in_kernel=True,
            )
            normalize(gate)

        return vllm_launch

    from aiter.ops.triton._triton_kernels.gated_delta_net.decode.fused_rearrange_sigmoid_gdr import (
        fused_rearrange_sigmoid_gated_delta_rule_update_kernel as recurrent_kernel,
    )
    from aiter.ops.triton.conv.causal_conv1d_update_single_token import (
        fused_reshape_causal_conv1d_update_single_token,
    )

    state_kb = batch * value_heads * dim * dim * state.element_size() // 1024
    bounds = sorted(int(key.rsplit("_", 1)[-1]) for key in aiter_config if key != "any")
    bucket = next(
        (f"STATE_KB_LEQ_{size}" for size in bounds if state_kb <= size), "any"
    )
    launch_options = dict(aiter_config[bucket])
    block_v = min(launch_options.pop("BV"), dim)
    query_starts = torch.arange(batch + 1, device=qkvz.device, dtype=torch.int32)
    z = torch.empty_like(core)
    z_view = z.view_as(core_view)

    def aiter_launch():
        mixed, beta, alpha = fused_reshape_causal_conv1d_update_single_token(
            qkvz,
            batch,
            heads,
            value_heads,
            dim,
            dim,
            ba,
            z,
            core,
            history_dim_first,
            weight,
            activation="silu",
            conv_state_indices=slots,
            qkvz_layout="flat",
        )
        # Same kernel and arguments as the normal wrapper, with the launch settings
        # from AITER #8549 so comparison need not replace the installed package.
        recurrent_kernel[(1, dim // block_v, batch * value_heads)](
            A_log=a_log,
            a=alpha.contiguous(),
            b=beta.contiguous(),
            dt_bias=dt_bias,
            beta=1.0,
            threshold=20.0,
            qkv=mixed,
            o=core,
            h0=state,
            ht=state,
            cu_seqlens=query_starts,
            ssm_state_indices=slots,
            num_accepted_tokens=None,
            scale=dim**-0.5,
            N=batch,
            T=batch,
            B=1,
            H=heads,
            HV=value_heads,
            K=dim,
            V=dim,
            BK=dim,
            BV=block_v,
            stride_qkv_l=mixed.stride(0),
            stride_qkv_hd=mixed.stride(1),
            stride_init_state_token=state.stride(0),
            stride_final_state_token=state.stride(0),
            stride_indices_seq=slots.stride(0),
            stride_indices_tok=1,
            INPLACE_FINAL_STATE=True,
            USE_QK_L2NORM_IN_KERNEL=True,
            IS_KDA=False,
            **launch_options,
        )
        normalize(z_view)

    return aiter_launch


def run_case(lesson, batch, options):
    inputs = lesson._fixtures(batch, *MODEL.values(), seed=options.seed)
    expected = lesson._reference(*inputs)
    # Their generated BF16 dot instructions truncate each product on gfx1151.
    external_expected = (
        lesson._reference(*inputs, truncate_tap_products=True)
        if options.external_site
        else expected
    )
    configs = [lesson._default_gdn_config(batch, *MODEL.values())]
    if options.sweep:
        configs = [
            lesson.FusedGDNConfig(threads, lanes, width)
            for threads, lanes, width in product(
                (128, 192, 256, 384, 512), (4, 8, 16), (2, 4)
            )
        ]
    if options.state_sweep:
        layouts = ((384, 16, 4), (256, 16, 4), (256, 8, 4))
        configs = [lesson.FusedGDNConfig(*layout) for layout in layouts]
        configs += [
            lesson.FusedGDNConfig(*layout, True, load, store, batch_first)
            for layout, (load, store), batch_first in product(
                layouts, ((0, 0), (0, 2), (2, 0), (2, 2), (1, 0), (3, 0)), (False, True)
            )
        ]
    if options.schedule_sweep:
        layouts = ((128, 16), (256, 16), (384, 16), (512, 8), (768, 16), (1024, 16))
        configs = [lesson.FusedGDNConfig(384, 16, 4)]
        configs += [
            lesson.FusedGDNConfig(threads, lanes, 4, True, 0, store, False, parallel)
            for (threads, lanes), (store, parallel) in product(
                layouts, ((0, False), (0, True), (2, True))
            )
        ]
    if options.streaming_sweep:
        layouts = (
            (32, 4),
            (32, 8),
            (32, 16),
            (64, 8),
            (64, 16),
            (128, 8),
            (128, 16),
            (256, 32),
        )
        configs = [
            lesson.FusedGDNConfig(384, 16, 4),
            lesson.FusedGDNConfig(256, 8, 4, True, 2, 2),
        ]
        configs += [
            lesson.FusedGDNConfig(
                threads, lanes, 4, False, load, store, separate_convolution=True
            )
            for (threads, lanes), (load, store) in product(
                layouts, ((0, 0), (2, 2), (1, 0))
            )
        ]
    if options.wide_streaming_sweep:
        configs = [
            lesson.FusedGDNConfig(
                threads, 32, width, False, load, store, order, separate_convolution=True
            )
            for (threads, width), (load, store), order in product(
                ((128, 4), (256, 2), (256, 4), (512, 4), (1024, 4)),
                ((0, 0), (2, 2), (3, 0), (1, 1)),
                (False, True),
            )
        ]
    if options.norm_streaming_sweep:
        layouts = (
            (256, 16, 4),
            (256, 32, 4),
            (512, 16, 4),
            (512, 32, 2),
            (512, 32, 4),
            (1024, 32, 4),
        )
        configs = [
            lesson.FusedGDNConfig(256, 32, 2, False, 2, 2, separate_convolution=True)
        ]
        configs += [
            lesson.FusedGDNConfig(
                *layout,
                False,
                policy,
                policy,
                separate_convolution=True,
                fuse_stream_norm=True,
            )
            for layout, policy in product(layouts, (0, 2))
        ]
    if options.rowpack_sweep:
        layouts = ((128, 32, 4), (256, 32, 2), (256, 32, 4), (512, 32, 4), (128, 16, 4))
        configs = [
            lesson.FusedGDNConfig(256, 32, 2, False, 2, 2, separate_convolution=True)
        ]
        configs += [
            lesson.FusedGDNConfig(
                *layout,
                False,
                2,
                2,
                separate_convolution=True,
                row_pack=pack,
                preload_state=preload,
            )
            for layout, pack, preload in product(layouts, (2, 4), (False, True))
        ]
    if options.io_sweep:
        configs = [
            lesson.FusedGDNConfig(
                256,
                32,
                2,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                prepare_waves=waves,
                prepare_vectorized=vectorized,
            )
            for waves, vectorized in product((1, 2, 4, 8), (False, True))
        ]
        configs += [
            lesson.FusedGDNConfig(
                *layout,
                separate_convolution=True,
                prepare_waves=4,
                prepare_vectorized=True,
                pointer_state_copy=True,
            )
            for layout in (
                (64, 32, 4),
                (128, 32, 4),
                (256, 32, 2),
                (256, 32, 4),
                (512, 32, 4),
            )
        ]
    if options.occupancy_sweep:
        layouts = (
            (64, 32, 4, 2),
            (128, 32, 4, 1),
            (256, 32, 2, 1),
            (256, 32, 4, 1),
            (256, 16, 4, 1),
            (512, 16, 4, 1),
        )
        configs = [
            lesson.FusedGDNConfig(
                threads,
                lanes,
                width,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                row_pack=pack,
                preload_state=early,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=minimum,
            )
            for (threads, lanes, width, pack), (early, minimum) in product(
                layouts,
                ((False, 0), (True, 0), (True, 2), (True, 4), (False, 8)),
            )
        ]
        configs += [
            lesson.FusedGDNConfig(
                threads,
                32,
                4,
                separate_convolution=True,
                row_pack=2,
                preload_state=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=2,
            )
            for threads in (32, 64, 128)
        ]
    if options.reduction_sweep:
        layouts = (
            (128, 32, 4),
            (256, 32, 1),
            (256, 32, 2),
            (256, 32, 4),
            (256, 16, 4),
            (512, 32, 2),
        )
        configs = [
            lesson.FusedGDNConfig(
                *layout,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=8,
                dpp_reduction=dpp,
                parallel_dot=parallel,
            )
            for layout, (dpp, parallel) in product(
                layouts,
                ((False, False), (True, False), (True, True)),
            )
        ]
    if options.value_fusion_sweep:
        layouts = ((128, 32, 4), (256, 32, 1), (256, 32, 2), (512, 32, 2))
        configs = [
            lesson.FusedGDNConfig(
                *layout,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=8,
                dpp_reduction=dpp,
                parallel_dot=parallel,
                fuse_value_convolution=fused,
            )
            for layout, fused, (dpp, parallel) in product(
                layouts,
                (False, True),
                ((False, False), (True, True)),
            )
        ]
    if options.epilogue_sweep:
        configs = [
            lesson.FusedGDNConfig(
                256,
                32,
                2,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=8,
                dpp_reduction=True,
                parallel_dot=True,
                fuse_value_convolution=fused,
                norm_waves=waves,
            )
            for fused, waves in product((False, True), (0, 1, 2, 4, 8))
        ]
    if options.compact_sweep:
        configs = [
            lesson.FusedGDNConfig(
                *layout,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=8,
                dpp_reduction=True,
                parallel_dot=True,
                fuse_value_convolution=inline_v,
                norm_waves=1,
                compact_qk=compact,
            )
            for layout, (inline_v, compact) in product(
                ((128, 32, 4), (256, 32, 1), (256, 32, 2), (256, 32, 4), (512, 32, 2)),
                ((True, False), (True, True), (False, True)),
            )
        ]
    if options.late_sweep:
        configs = [
            lesson.FusedGDNConfig(
                *layout,
                load_policy=2,
                store_policy=2,
                separate_convolution=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=8,
                dpp_reduction=True,
                parallel_dot=parallel,
                fuse_value_convolution=inline_v,
                norm_waves=1,
                compact_qk=True,
                late_qk_scale=late,
            )
            for layout, (inline_v, parallel, late) in product(
                ((128, 32, 4), (256, 32, 1), (256, 32, 2), (256, 32, 4), (512, 32, 2)),
                (
                    (True, True, False),
                    (True, True, True),
                    (True, False, True),
                    (False, True, True),
                ),
            )
        ]
    if options.config:
        configs = [
            lesson.FusedGDNConfig(*(int(entry) for entry in value.split(":")))
            for value in options.config
        ]
    variants = {}
    for config in configs:
        name = f"flydsl-t{config.threads}-k{config.key_lanes}-v{config.state_width}"
        if (
            config.share_dynamics
            or config.load_policy
            or config.store_policy
            or config.batch_first
            or config.parallel_dot
        ):
            name += f"-d{int(config.share_dynamics)}-l{config.load_policy}-s{config.store_policy}-b{int(config.batch_first)}"
        if config.parallel_dot:
            name += "-parallel-dot"
        if config.separate_convolution:
            name += "-streamed-state"
        if config.fuse_stream_norm:
            name += "-norm-in-block"
        if config.row_pack > 1 or config.preload_state:
            name += f"-rows{config.row_pack}-prefetch{int(config.preload_state)}"
        if config.prepare_waves != 1 or config.prepare_vectorized:
            name += (
                f"-prepare{config.prepare_waves}-vector{int(config.prepare_vectorized)}"
            )
        if config.pointer_state_copy:
            name += "-pointer-state"
        if config.state_waves_per_eu:
            name += f"-minwaves{config.state_waves_per_eu}"
        if config.dpp_reduction:
            name += "-dpp" if config.dpp_reduction == 1 else "-dpp-cross-row"
        if config.fuse_value_convolution:
            name += "-value-in-state"
        if config.norm_waves:
            name += f"-vector-norm{config.norm_waves}"
        if config.compact_qk:
            name += "-bf16-qk"
        if config.late_qk_scale:
            name += "-scale-after-dot"
        variants[name] = lambda args, out, config=config: (
            lambda: lesson.fused_gdn_decode(*args, out=out, config=config)
        )
    if options.external_site is not None:
        variants["vllm-packed-triton"] = lambda args, out: _external_launch(
            args, out, None
        )
    if options.aiter_pr_config is not None:
        config_table = json.loads(options.aiter_pr_config.read_text())["fp32"]["decode"]
        variants["aiter-8549-tuned"] = lambda args, out: _external_launch(
            args, out, config_table
        )

    graphs = {}
    # Keep each captured graph's bound buffers alive through the final round.
    allocations = []
    for name, factory in variants.items():
        args = (*inputs[:2], inputs[2].clone(), inputs[3].clone(), *inputs[4:])
        output = torch.empty_like(expected[0])
        allocations.append((args, output))
        launch = factory(args, output)
        launch()
        if name.startswith("flydsl-"):
            _check(output, args, expected)
        else:
            _check(output, args, external_expected)
            torch.testing.assert_close(output, expected[0], rtol=0.02, atol=0.005)
        graphs[name] = graph_for(launch, options.nodes)
        print(f"B={batch} ready {name}", file=sys.stderr, flush=True)
    results = measure_graphs(
        graphs,
        nodes=options.nodes,
        rounds=options.rounds,
        replays=options.replays,
        seed=options.seed,
    )
    print(
        f"B={batch} "
        + str(sorted(results, key=lambda key: results[key]["median_us"])[:5]),
        file=sys.stderr,
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 8, 16])
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--compact-sweep",
        action="store_true",
        help="compare BF16 convolution staging with FP32-normalized staging",
    )
    parser.add_argument(
        "--late-sweep",
        action="store_true",
        help="apply Q/K normalization factors after the dot products",
    )
    parser.add_argument(
        "--state-sweep",
        action="store_true",
        help="sweep the state copy policies and traversal",
    )
    parser.add_argument(
        "--schedule-sweep",
        action="store_true",
        help="sweep wider blocks and parallel dot scheduling",
    )
    parser.add_argument(
        "--streaming-sweep",
        action="store_true",
        help="sweep smaller independent recurrent-state tiles",
    )
    parser.add_argument(
        "--wide-streaming-sweep",
        action="store_true",
        help="sweep wave-owned rows and tiling order",
    )
    parser.add_argument(
        "--norm-streaming-sweep",
        action="store_true",
        help="fuse gated RMSNorm with streamed state tiles",
    )
    parser.add_argument(
        "--rowpack-sweep",
        action="store_true",
        help="reuse Q/K across several state row tiles",
    )
    parser.add_argument(
        "--io-sweep",
        action="store_true",
        help="compare vectorized convolution and state copy atoms",
    )
    parser.add_argument(
        "--occupancy-sweep",
        action="store_true",
        help="compare state load order, block size, and wave occupancy",
    )
    parser.add_argument(
        "--reduction-sweep",
        action="store_true",
        help="compare shuffle and RDNA DPP reductions",
    )
    parser.add_argument(
        "--value-fusion-sweep",
        action="store_true",
        help="fuse each value channel convolution with its recurrent row",
    )
    parser.add_argument(
        "--epilogue-sweep",
        action="store_true",
        help="compare vector copies and wave groups for gated RMSNorm",
    )
    parser.add_argument(
        "--config", nargs="+", help="GDN config fields separated by colons"
    )
    parser.add_argument(
        "--external-site", type=Path, help="site-packages with editable vLLM and AITER"
    )
    parser.add_argument(
        "--aiter-pr-config",
        type=Path,
        help="the gfx1151 tuned rearrange config from AITER #8549",
    )
    parser.add_argument("--nodes", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument("--seed", type=int, default=4102)
    options = parser.parse_args()
    if min(*options.batch, options.nodes, options.rounds, options.replays) <= 0:
        parser.error("batch and timing parameters must be positive")
    if options.aiter_pr_config and not options.external_site:
        parser.error("--aiter-pr-config requires --external-site")
    if options.external_site:
        site.addsitedir(str(options.external_site))
    report = device_info()
    report.update(
        model=MODEL,
        seed=options.seed,
        convolution_products={"flydsl": "fp32", "triton": "bf16 toward zero"},
        nodes=options.nodes,
        rounds=options.rounds,
        replays=options.replays,
    )
    lesson = load_lesson("01-fused-gdn-decode")
    report["cases"] = {
        batch: run_case(lesson, batch, options) for batch in options.batch
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
