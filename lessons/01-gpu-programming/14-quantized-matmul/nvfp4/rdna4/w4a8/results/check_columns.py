"""Verify every column on selected catalog cases, using original weights."""

import argparse
import json
from pathlib import Path

import benchmark as b
import torch
from catalog import PROJECTIONS, TOKENS
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_activation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("folder", type=Path)
parser.add_argument("target", type=Path)
cases = parser.add_mutually_exclusive_group()
cases.add_argument(
    "--extra",
    action="store_true",
    help="Exercise partial waves and fused WMMA tile boundaries",
)
cases.add_argument(
    "--retile",
    action="store_true",
    help="Check every changed WMMA schedule against original checkpoint weights",
)
cases.add_argument(
    "--narrow", action="store_true", help="Check the narrow output and batch boundaries"
)
cases.add_argument(
    "--striped",
    action="store_true",
    help="Check alternating K stages at full and partial row tiles",
)
cases.add_argument(
    "--panels",
    action="store_true",
    help="Check BA row tails and KV-A column boundaries",
)
cases.add_argument(
    "--streaming",
    action="store_true",
    help="Check cache policy transitions for 64-row tiles",
)
cases.add_argument(
    "--counters",
    action="store_true",
    help="Check conversion and split-K grid boundaries",
)
cases.add_argument(
    "--partitions",
    action="store_true",
    help="Check every row count and aligned width on both retiled ranges",
)
cases.add_argument(
    "--pairs", action="store_true", help="Check the full-width BA fusion transitions"
)
args = parser.parse_args()
if args.retile:
    from dataclasses import asdict

    from previous.config import select_schedule as control
    from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule

projections = list(PROJECTIONS)
if args.extra:
    projections = [
        (n, k)
        for n in (96, 576, 2048, 4096, 6144, 8192, 16384)
        for k in (2304, 3840, 4864, 7936)
    ]
    projections.extend(
        (n, k)
        for n in (1024, 1040, 4112, 8256)
        for k in (3072, 3840, 4096, 5120, 6144, 8192)
    )
    projections.extend(
        (n, 2048)
        for n in (
            1024,
            1040,
            1536,
            2048,
            3072,
            4096,
            6144,
            7168,
            8192,
            12288,
            16384,
            28672,
        )
    )
if args.pairs:
    projections = [(96, 5120)]
if args.partitions:
    projections = [
        (n, k)
        for first, k in ((4608, 2048), (6656, 5120))
        for n in range(first, first + 513, 64)
    ]
if args.counters:
    projections = [(n, k) for n, k in PROJECTIONS if 1024 < n <= 8192 and k >= 5120] + [
        (4544, 2048),
        (4608, 2048),
        (4864, 2048),
        (5120, 2048),
        (5184, 2048),
        (6592, 5120),
        (6656, 5120),
        (6912, 5120),
        (7232, 5120),
        (1056, 2048),
        (2016, 3072),
        (2112, 6144),
        (5088, 8192),
        (5120, 8192),
        (5184, 8192),
        (8256, 6144),
    ]
if args.streaming:
    projections = [(n, k) for n, k in projections if n > 1024] + [
        (4608, 6144),
        (5504, 5120),
        (15360, 4096),
        (16896, 8192),
        (5120, 16384),
    ]
if args.panels:
    projections = [(96, 5120)] + [(n, 7168) for n in range(288, 1057, 32)]
if args.striped:
    projections = [(n, k) for n, k in PROJECTIONS if n in (4096, 5120) and k >= 6144]
    projections.extend([(2112, 6144), (3072, 8192), (4608, 14336), (5120, 6400)])
if args.narrow:
    projections = [
        (n, k)
        for n in (
            96,
            240,
            256,
            272,
            320,
            384,
            496,
            512,
            560,
            576,
            592,
            640,
            768,
            896,
            1008,
            1024,
            1040,
        )
        for k in (3072, 3840, 4096, 5120, 6144, 7168, 8192)
    ]
folder, target = args.folder, args.target
with torch.inference_mode(), target.open("w") as f:
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    for j, (n, k) in enumerate(projections):
        if args.pairs:
            ms = (
                list(range(448, 515))
                + list(range(2672, 2706))
                + [
                    2751,
                    2752,
                    2784,
                    2815,
                    2816,
                    2817,
                    3072,
                    4095,
                    4096,
                    4097,
                    8191,
                    8192,
                    8193,
                    12288,
                    16384,
                ]
            )
        elif args.partitions:
            ms = list(range(33, 65))
        elif args.counters:
            ms = [32, 33, 47, 48, 63, 64, 65, 96, 124, 125, 127, 128, 129]
        elif args.streaming:
            ms = [32, 33, 40, 47, 48, 49, 55, 56, 57, 63, 64, 65]
        elif args.panels:
            if n == 96:
                ms = (
                    list(range(32, 258))
                    + list(range(479, 514))
                    + [
                        2048,
                        2815,
                        2816,
                        2817,
                        3071,
                        3072,
                        3073,
                        4095,
                        4096,
                        4097,
                        8191,
                        8192,
                        8193,
                        16384,
                    ]
                )
            else:
                ms = list(range(8, 18))
        elif args.narrow:
            ms = list(range(3, 18 if n == 96 and k == 5120 else 10))
        elif args.striped:
            ms = [33, 40, 47, 48, 49, 55, 56, 63, 64]
            if (n, k) == (5120, 17408):
                ms.extend((95, 96, 97))
        elif args.retile:
            ms = [
                m
                for m in TOKENS
                if asdict(select_schedule(m, n, k)) != asdict(control(m, n, k))
            ]
        else:
            ms = [m for m in TOKENS if (cfg := select_activation(m, n, k)) and cfg[1]]
        if not ms:
            continue
        torch.manual_seed(494683 + j)
        w, s, factor = b.weights(folder, n, k)
        # Weight preparation can overwrite the original storage in place.
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s.clone(), requires_grad=False)
        layer.weight_global_scale = torch.tensor(
            factor, dtype=torch.float32, device="cuda"
        )
        kernel.process_weights_after_loading(layer)
        inputs = []
        actual = []
        for m in ms:
            torch.manual_seed(494683 + j + 100 * m)
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            inputs.append(x)
            actual.append(kernel.apply_weights(layer, x))
        a, t = b.ops.scaled_fp8_quant(torch.cat(inputs), use_per_token_if_dynamic=True)
        a = a.float()
        lut = torch.tensor(
            [0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device="cuda",
        )
        blocks = []
        for i in range(0, n, 2048):
            piece = w[i : i + 2048]
            ids = torch.stack((piece & 15, piece >> 4), dim=-1).flatten(1)
            decoded = lut[ids.long()].reshape(len(piece), -1, 16)
            dense = decoded * s[i : i + 2048].float().unsqueeze(-1)
            blocks.append(a @ dense.flatten(1).T)
        ref = torch.cat(blocks, 1) * t.reshape(-1, 1) * factor
        for m, y, r in zip(ms, actual, ref.split(ms), strict=True):
            e = (y.float() - r).norm() / r.norm().clamp_min(1e-20)
            assert y.isfinite().all() and e < 0.005, (m, n, k, e)
            print(
                json.dumps({"m": m, "n": n, "k": k, "relative_l2": e.item()}),
                file=f,
                flush=True,
            )
        print(n, k, len(ms), flush=True)
        del layer, w, s, a, t, actual, inputs
