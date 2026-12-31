"""Compare BF16 SwiGLU epilogues directly with the installed vLLM activation.

For each sign and magnitude below 512, exercise all 128 BF16 significands
of the second operand at a few powers of two. Summarize ties, subnormals,
and saturation separately from the range seen on real shared experts.
"""

import argparse
import json
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .ordered import _silu, _act


@flyc.kernel
def _precision(
    x: fx.Tensor,
    w: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    MODE: fx.Constexpr,
    ROUND: fx.Constexpr,
):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    a = fx.flat_divide(fx.rocdl.make_buffer_tensor(x, max_size=False), (1, 1))
    b = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 1))
    c = fx.flat_divide(fx.rocdl.make_buffer_tensor(h, max_size=False), (1, 1))
    d = fx.flat_divide(fx.rocdl.make_buffer_tensor(s, max_size=False), (1, 1))
    copy = fx.make_copy_atom(fx.rocdl.BufferCopy16b(0), fx.BFloat16)
    t = fx.make_rmem_tensor(1, fx.BFloat16)
    row = i // 128
    col = i % 128
    fx.copy(copy, fx.slice(a, (0, None, row, col)), t)
    gate = t[0].to(fx.Float32)
    fx.copy(copy, fx.slice(b, (0, None, row, col)), t)
    up = t[0].to(fx.Float32)
    result = _silu(gate, MODE)
    if fx.const_expr(ROUND):
        result = result.to(fx.BFloat16).to(fx.Float32)
    t[0] = (result * up).to(fx.BFloat16)
    fx.copy(copy, t, fx.slice(c, (0, None, row, col)))
    t[0] = _act(gate, MODE).to(fx.BFloat16)
    fx.copy(copy, t, fx.slice(d, (0, None, row, col)))


@flyc.jit
def _launch(
    x: fx.Tensor,
    w: fx.Tensor,
    h: fx.Tensor,
    s: fx.Tensor,
    MODE: fx.Constexpr,
    ROUND: fx.Constexpr,
    BLOCKS: fx.Constexpr,
    stream: fx.Stream,
):
    _precision(x, w, h, s, MODE, ROUND).launch(
        grid=(BLOCKS, 1, 1), block=(256, 1, 1), stream=stream
    )


def evaluate(gate, up, mode, rounded):
    h = torch.empty_like(gate)
    s = torch.empty_like(gate)
    stream = fx.Stream(torch.cuda.current_stream())
    ts = (gate, up, h, s)
    params = (mode, int(rounded), gate.numel() // 256, stream)
    fn = flyc.compile(
        _launch,
        *[flyc.from_torch_tensor(t, use_32bit_stride=True) for t in ts],
        *params,
        compile_only=True,
    )
    fn(*ts, *params)
    return h, s


def delta(x, y, gate):
    mismatch = x.view(torch.int16) != y.view(torch.int16)
    changed = mismatch.any(dim=1)
    scale = gate[:, 0].abs().float()
    scope = (scale >= 2**-24) & (scale <= 64)
    return dict(
        total=x.numel(),
        differences=int(mismatch.sum()),
        ordinary_count=int(scope.sum()) * x.shape[1],
        ordinary=int(mismatch[scope].sum()),
        gates=int(changed.sum()),
        examples=gate[:, 0][changed & scope][:12].tolist(),
        largest=float((x.float() - y.float()).abs().max()),
    )


def trial(args, activation, file):
    from integration.shared import _activation_mode

    label = _activation_mode(activation)
    assert label in ("compiled", "hip")
    mag = torch.arange(0x4400, device="cuda", dtype=torch.int32)
    gate = (
        torch.cat((mag, mag + 0x8000))
        .to(torch.int16)
        .view(torch.bfloat16)[:, None]
        .expand(-1, 128)
        .contiguous()
    )
    scalar = torch.sigmoid(gate)
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    for exponent in args.powers:
        up = (
            (torch.arange(128, device="cuda", dtype=torch.float32) + 128)
            .mul_(2.0 ** (exponent - 7))
            .bfloat16()
            .expand_as(gate)
            .contiguous()
        )
        expected = activation(torch.cat([gate, up], dim=1))
        assert torch.isfinite(expected).all()
        for mode in args.sigmoid:
            h, s = evaluate(gate, up, mode, label == "hip")
            assert torch.isfinite(h).all() and torch.isfinite(s).all()
            row = dict(
                arch=arch,
                activation=label,
                exponent=exponent,
                sigmoid=mode,
                hidden=delta(expected, h, gate),
                scale=delta(scalar, s, gate),
            )
            print(json.dumps(row, allow_nan=False), file=file, flush=True)
            print(
                arch,
                label,
                exponent,
                mode,
                [
                    (v["ordinary"], v["differences"])
                    for v in (row["hidden"], row["scale"])
                ],
                flush=True,
            )


if __name__ == "__main__":
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--sigmoid", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--powers", type=int, nargs="+", default=[0, -8, 7])
    p.add_argument(
        "--modes", nargs="+", choices=("compiled", "hip"), default=["compiled", "hip"]
    )
    a = p.parse_args()
    with (
        a.out.open("x") as file,
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for mode in a.modes:
            config = VllmConfig(
                compilation_config=CompilationConfig(
                    mode=3, custom_ops=["none" if mode == "compiled" else "all"]
                )
            )
            with set_current_vllm_config(config):
                trial(a, SiluAndMul(), file)
