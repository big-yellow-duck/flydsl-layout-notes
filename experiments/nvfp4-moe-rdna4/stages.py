"""Screen preparation and reduction using resident activations and verify every variant."""

import argparse
from pathlib import Path
from statistics import median

import torch
from common import SHAPES, append, capture, device, digest, load, measure
from tune import rows


def encode(p, v):
    lines, k = v.shape
    codes = torch.empty_like(v, dtype=torch.float8_e4m3fn)
    scale = v.new_empty(lines, dtype=torch.float32)

    def invoke(key):
        stream = p.fx.Stream(torch.cuda.current_stream())
        if key == 0:
            p._launch_quantize_impl(v, codes, scale, k, True, stream)
        else:
            p._launch_encode_impl(v, codes, scale, k, key - 1, stream)

    graphs = {0: capture(lambda: invoke(0))}
    want = (codes.view(torch.uint8).clone(), scale.clone())
    # Two workgroup reductions, plus a single-wave variant on narrow rows.
    sizes = (32, 64, 96, 128, 160, 192, 256, ((k + 255) // 256) * 32)
    for style in range(16):
        threads = sizes[style % 8]
        if (
            threads * 8 > k + 255
            or threads * 8 * 5 < k
            or (style % 8 == 7 and threads in sizes[:7])
            or (threads == 32 and style >= 8)
        ):
            continue
        key = style + 1
        codes.view(torch.uint8).fill_(255)
        scale.fill_(float("nan"))
        graphs[key] = capture(lambda key=key: invoke(key))
        assert torch.equal(codes.view(torch.uint8), want[0])
        assert torch.equal(scale, want[1])
    return graphs


def reduce_routes(p, parts, ids, e, h, top):
    out = parts.new_empty((len(parts) // top, h))

    def invoke(key):
        stream = p.fx.Stream(torch.cuda.current_stream())
        if key < 128:
            p._launch_reduce_impl(parts, ids, out, e, h, top, key, stream)
        else:
            p._launch_finish_impl(parts, ids, out, e, h, top, key - 128, stream)

    default = min(8, (h & -h) // 32)
    graphs = {default: capture(lambda: invoke(default))}
    want = out.clone()
    assert want.float().isfinite().all()
    for width in (1, 2, 4, 8):
        if h % (width * 32):
            continue
        for key in [width] + [
            128 + width + 16 * j for j in range(8) if width > 1 or j < 4
        ]:
            if key == default:
                continue
            out.fill_(float("nan"))
            graphs[key] = capture(lambda key=key: invoke(key))
            assert torch.equal(out, want)
    return graphs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms",
        nargs="+",
        type=int,
        default=[1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--time-us", type=int, default=900)
    args = parser.parse_args()
    p = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"], r["stage"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        h, i, e, top = SHAPES[model]
        for m in args.ms:
            for stage in ("token", "route", "reduce"):
                if (model, m, stage) in done:
                    continue
                count = m if stage == "token" else m * top
                width = i if stage == "route" else h
                seed = 173 + count + width
                rng = torch.Generator(device="cuda").manual_seed(seed)
                v = torch.randn(
                    count, width, dtype=torch.bfloat16, device="cuda", generator=rng
                )
                if stage == "reduce":
                    ids = torch.randint(
                        e, (count,), dtype=torch.int32, device="cuda", generator=rng
                    )
                    ids[::19] = -1
                    v[::19] = float("nan")
                    graphs = reduce_routes(p, v, ids, e, h, top)
                else:
                    if len(v) > 1:
                        v[0].zero_()
                    graphs = encode(p, v)
                times = measure(
                    graphs, args.rounds, target_us=args.time_us, warmup_us=1000
                )
                fastest = min(times, key=lambda k: median(times[k]))
                original = next(iter(graphs))
                print(
                    model,
                    m,
                    stage,
                    original,
                    round(median(times[original]), 3),
                    fastest,
                    round(median(times[fastest]), 3),
                    flush=True,
                )
                append(
                    args.out,
                    {
                        "model": model,
                        "m": m,
                        "stage": stage,
                        "seed": seed,
                        "base": original,
                        "fastest": fastest,
                        "us": times,
                    },
                )
                del graphs, v


if __name__ == "__main__":
    main()
