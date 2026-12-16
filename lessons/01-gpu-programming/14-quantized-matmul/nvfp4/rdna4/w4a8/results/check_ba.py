"""Verify BA tiles and reproduce each dot reduction using reordered K16 groups."""

import argparse

import benchmark as b
import torch
from previous.activation import quantize_or_dot
from previous.config import select_activation as old_activation
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_activation


def check_panels(kernel, halves=False, dot_stream=False, lds_words=False, tall=False):
    cases = (
        (
            96,
            5120,
            (
                9,
                10,
                11,
                16,
                17,
                24,
                25,
                32,
                33,
                40,
                41,
                48,
                49,
                63,
                64,
                65,
                80,
                81,
                161,
                224,
                255,
                256,
            ),
        ),
        (576, 7168, (3,)),
    )
    if halves or dot_stream or lds_words or tall:
        if tall:
            from tall_shapes import cases as boundaries
            from tall_shapes import route
        elif lds_words:
            from word_shapes import cases as boundaries
            from word_shapes import route
        elif dot_stream:
            from dot_shapes import cases as boundaries
            from dot_shapes import route
        else:
            from halves_shapes import cases as boundaries
            from halves_shapes import route

        cases = [
            (n, k, selected)
            for n, k, sizes in boundaries()
            if (selected := [m for m in sizes if route(m, n, k) != "control"])
        ]
    for n, k, sizes in cases:
        d = torch.arange(n, device="cuda")
        values = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda")
        if lds_words or tall:
            # Make both halves of a K128 panel different, including the
            # scale at the end of one word and the start of the next.
            values = torch.tensor(
                [0.125, 1.0, 0.5, 4.0, 0.25, 2.0, 8.0, 16.0], device="cuda"
            )
        groups = torch.arange(k // 16, device="cuda")
        scales = values[(d[:, None] + groups[None, :]) % len(values)].to(b.FP8)
        for start in range(0, k, n):
            src = (d + start) % k
            w = torch.zeros((n, k // 2), device="cuda", dtype=torch.uint8)
            w[d, src // 2] = (2 << (4 * (src % 2))).byte()
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
            layer.weight_global_scale = torch.ones((), device="cuda")
            kernel.process_weights_after_loading(layer)
            diagonal = values[(d + src // 16) % len(values)]
            for m in sizes:
                x = torch.randn(m, k, device="cuda", dtype=b.BF16)
                if m == 2:
                    # Check both rows at every position and exercise the scale floor.
                    x[(start // n) % 2].mul_(2**-16)
                elif m >= 3:
                    x[0].zero_()
                    x[1].mul_(2**-16)
                    x[2].fill_(1.3671875)
                    x[2, 0] = 1.53125
                a, scale = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                ref = (a.float()[:, src] * diagonal * scale.reshape(m, 1)).to(b.BF16)
                y = kernel.apply_weights(layer, x)
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
        print(n, k, sizes, "exact", flush=True)


@torch.inference_mode()
def check_order(kernel, m, n, k):
    x = torch.randn(m, k, device="cuda", dtype=b.BF16)
    w = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(48, 66, (n, k // 16), device="cuda", dtype=torch.uint8)

    def layer(weight, s):
        obj = torch.nn.Module()
        obj.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        obj.weight_scale = torch.nn.Parameter(
            s.clone().view(b.FP8), requires_grad=False
        )
        obj.weight_global_scale = torch.tensor(0.125, device="cuda")
        kernel.process_weights_after_loading(obj)
        return obj

    current = layer(w, scales)
    out = kernel.apply_weights(current, x)
    width, columns = select_activation(m, n, k)
    assert (width, columns) == old_activation(m, n, k)
    if width == 16:
        assert columns == 16 and k % 512 == 0
        # The original lanes visit g, g+8, g+16 and g+24. Give them
        # consecutive groups in that order in both operands.
        perm = (
            torch.arange(k // 16, device="cuda")
            .view(-1, 8, 4)
            .transpose(1, 2)
            .flatten()
        )
        x = x.view(m, -1, 16).index_select(1, perm).reshape(m, k)
        w = w.view(n, -1, 8).index_select(1, perm).reshape(n, k // 2)
        scales = scales.index_select(1, perm)
    else:
        assert columns == 48
    ref = layer(w, scales)
    target = torch.empty_like(out)
    quantize_or_dot(
        x,
        ref.weight,
        ref.weight_scale,
        ref.weight_global_scale.reshape(1),
        target,
        width,
        columns,
    )
    assert torch.equal(out, target), (m, n, k)
    print("ok", m, n, k, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--halves", action="store_true")
    parser.add_argument("--dot-stream", action="store_true")
    parser.add_argument("--lds-words", action="store_true")
    parser.add_argument("--tall", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(19529)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    check_panels(kernel, args.halves, args.dot_stream, args.lds_words, args.tall)
    if args.halves or args.dot_stream or args.lds_words or args.tall:
        return
    for m, n, k in [
        (9, 96, 5120),
        (10, 96, 5120),
        (3, 576, 7168),
        (3, 384, 6144),
        (7, 128, 4096),
        (3, 448, 3072),
        (4, 256, 2048),
        (161, 96, 5120),
        (176, 96, 5120),
        (192, 96, 5120),
        (224, 96, 5120),
        (240, 96, 5120),
        (255, 96, 5120),
        (256, 96, 5120),
    ]:
        check_order(kernel, m, n, k)


if __name__ == "__main__":
    main()
