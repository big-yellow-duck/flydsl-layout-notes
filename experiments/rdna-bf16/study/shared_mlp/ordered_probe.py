"""Locate bit differences at shared SwiGLU, sigmoid and down outputs.

Supplied rank-local tensors use the names x, w, g and d in physical layer
order. Only the numerical comparison and timing samples are exported.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def inputs(args, m, pitch):
    import torch
    from .bench import weights

    if args.inputs:
        from safetensors.torch import load_file

        data = load_file(str(args.inputs), device="cuda:0")
        assert set(data) >= {"x", "w", "g", "d"}
        width = 512 // args.tp
        for name, n, k in (
            ("x", m, 2048),
            ("w", 2 * width, 2048),
            ("g", 1, 2048),
            ("d", 2048, width),
        ):
            t = data[name]
            assert (
                t.shape == (args.layers, n, k)
                and t.dtype == torch.bfloat16
                and t.is_contiguous()
            )
            if pitch != k and name in ("w", "g"):
                y = t.new_empty((*t.shape[:2], pitch)).fill_(float("nan"))[..., :k]
                data[name] = y.copy_(t)
        return list(zip(*(data[k] for k in "xwgd"), strict=True))
    return [
        (w.new_empty((m, 2048)).normal_(), w, g, d)
        for w, g, d in weights(pitch, args.layers, args.weights, args.tp, args.rank)
    ]


def delta(ref, obs):
    import torch

    x, y = torch.stack(ref), torch.stack(obs)
    changed = x.view(torch.int16) != y.view(torch.int16)
    gap = (x.float() - y.float()).abs()
    rel = gap.flatten(1).norm(dim=-1) / x.float().flatten(1).norm(dim=-1).clamp_min(
        1e-12
    )
    stats = dict(
        size=x.numel(),
        changed=int(changed.sum()),
        layers=int(changed.flatten(1).any(1).sum()),
        max_abs=float(gap.max()),
        max_relative=float(rel.max()),
    )
    assert stats["max_relative"] < 0.008
    return stats


def run(args, method):
    import torch
    from .bench import capture, check, native, trial
    from .ordered import Ordered, parameters, checked
    from integration.shared import _activation_mode, plans, parse, _run

    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    pitch = 2048 if arch == "gfx1201" else 2112
    mode = _activation_mode(method)
    assert mode == args.mode
    assert args.rank < args.tp and (not args.inputs or len(args.ms) == 1)
    width = 512 // args.tp
    torch.manual_seed(args.seed)
    evict = torch.ones(64 << 20, device="cuda")
    standard = (
        plans(parse(arch, json.loads(args.table.read_bytes()))) if args.table else {}
    )
    if args.mode == "compiled":
        for key, (u, d) in standard.items():
            if u:
                p, *tail = u
                standard[key] = (((*p[:-1], 1), *tail), d)
    code = sha256(Path(__file__).with_name("ordered.py").read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        for m in args.ms:
            batch = inputs(args, m, pitch)
            key = (m, 2 * width, 2048, pitch)

            def regular(x, w, g, d):
                h = method(native(x, w, None))
                y = native(h, d, None)
                return torch.sigmoid(native(x, g, None)) * y

            calls = {"stock": regular, "repeat": regular}
            if key in standard:

                def previous(x, w, g, d, plan=standard[key]):
                    return _run(plan, x, w, g, d, method)

                calls["previous"] = previous
            h0 = [method(native(x, w, None)) for x, w, g, d in batch]
            s0 = [torch.sigmoid(native(x, g, None)) for x, w, g, d in batch]
            y0 = [regular(*ts) for ts in batch]
            stats = {}
            for sig in args.sigmoid:
                u = parameters(
                    m,
                    True,
                    Ordered(
                        rows=m if m < 4 else (2 if m % 2 == 0 else 1),
                        waves=1,
                        sigmoid=sig,
                        k_chunk=16 if arch == "gfx1151" else 8,
                    ),
                    width,
                    fused_activation=mode == "compiled",
                )
                d0 = parameters(
                    m, False, Ordered(rows=m, columns=1, waves=4, preload=1), width
                )

                def full(x, w, g, d, up=u, down=d0):
                    h, s = checked(True, (x, w, g), up)
                    return checked(False, (h, d, s), down)

                calls[f"ordered{sig}"] = full
                h1, s1 = zip(*(checked(True, (x, w, g), u) for x, w, g, d in batch))
                y1 = [
                    checked(False, (h, d, s), d0)
                    for h, s, (_, _, _, d) in zip(h0, s0, batch, strict=True)
                ]
                combined = [full(*ts) for ts in batch]
                stats[str(sig)] = {
                    name: delta(a, b)
                    for name, a, b in (
                        ("swiglu", h0, h1),
                        ("sigmoid", s0, s1),
                        ("isolated_down", y0, y1),
                        ("combined", y0, combined),
                    )
                }
            if "previous" in calls:
                stats["previous"] = dict(
                    combined=delta(y0, [calls["previous"](*ts) for ts in batch])
                )
            graphs = [capture(f, batch) for f in calls.values()]
            err = check(graphs)
            times = trial(graphs, args.rounds, args.seed + m, evict, args.layers)
            latency = times["times"]["rotate" if args.layers > 1 else "read"]
            record = dict(
                arch=arch,
                shape=key,
                tp=args.tp,
                rank=args.rank,
                layers=args.layers,
                rounds=args.rounds,
                seed=args.seed,
                checkpoint=bool(args.weights or args.inputs),
                actual=bool(args.inputs),
                mode=mode,
                methods=list(calls),
                checks=stats,
                relative_l2=err,
                source_sha=code,
                **times,
            )
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
            print(
                key,
                mode,
                *(round(median(v), 2) for v in latency),
                [[v["changed"] for v in row.values()] for row in stats.values()],
                flush=True,
            )
            del graphs, batch


if __name__ == "__main__":
    import torch
    from vllm.config import VllmConfig, CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul

    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tp", type=int, choices=(1, 2), default=2)
    p.add_argument("--rank", type=int, default=0, choices=(0, 1))
    p.add_argument("--ms", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument(
        "--sigmoid", type=int, nargs="+", choices=(0, 1, 2, 3), default=(0, 1, 2, 3)
    )
    p.add_argument("--seed", type=int, default=735913)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--table", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--mode", choices=("hip", "compiled"), default="compiled")
    args = p.parse_args()
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=3, custom_ops=["none" if args.mode == "compiled" else "all"]
        )
    )
    with (
        torch.inference_mode(),
        set_current_vllm_config(config),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args, SiluAndMul())
