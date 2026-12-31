"""Replay larger shared-expert matmuls with the original activation as control."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def signature(root, plan, controls):
    h = sha256()
    for path in (
        root / "wide_bench.py",
        root / "wide.py",
        root / "kernels.py",
        root / "bench.py",
        plan,
        controls,
    ):
        h.update(path.read_bytes())
    return h.hexdigest()


def setup(method, arch, table, m, tp, specs, stage, inputs):
    import torch
    from .bench import independent, native
    from .wide import parameters, Matrix, checked
    from integration.shared import _activation_mode

    pitch = 2048 if arch == "gfx1201" else 2112
    width = 512 // tp
    mode = _activation_mode(method)
    uk, up = independent(table, arch, m, width * 2, 2048, pitch)
    dk, down = independent(table, arch, m, 2048, width, width)

    def first(x, w, g, gemm):
        return method(gemm(x, w, None)), torch.sigmoid(native(x, g, None))

    def last(h, d, s, gemm):
        return gemm(h, d, None) * s

    def param(c, top):
        return (
            parameters(
                m, top, Matrix(**c), width, fused_activation=top and mode == "compiled"
            )
            if c
            else None
        )

    if stage == "up":
        data = [(x, w, g) for x, w, g, d in inputs]
        choices = [
            lambda x, w, g, op=op: first(x, w, g, op) for op in (native, native, up)
        ]
        choices.extend(
            lambda *ts, p=param(c, True): checked(True, ts, p) for c in specs
        )
    elif stage == "down":
        data = []
        for x, w, g, d in inputs:
            h, scale = first(x, w, g, native)
            data.append((h, d, scale))
        choices = [
            lambda h, d, s, op=op: last(h, d, s, op) for op in (native, native, down)
        ]
        choices.extend(
            lambda *ts, p=param(c, False): checked(False, ts, p) for c in specs
        )
    else:
        assert stage == "shared"

        def full(a, b, c):
            u, v = param(c.get("up"), True), param(c.get("down"), False)

            def call(x, w, g, d):
                h, scale = checked(True, (x, w, g), u) if u else first(x, w, g, a)
                return checked(False, (h, d, scale), v) if v else last(h, d, scale, b)

            return call

        data = inputs
        choices = [full(native, native, {}) for _ in range(2)] + [full(up, down, {})]
        choices.extend(full(up, down, s) for s in specs)
    return [uk, dk], data, choices


def measure(args, method):
    import torch
    from .bench import weights, capture, check, trial, native
    from integration.shared import _activation_mode

    assert _activation_mode(method) == args.mode, (_activation_mode(method), args.mode)
    assert args.tp > args.rank >= 0 and 1 <= args.layers <= 40 and args.rounds > 0
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    pitch = 2048 if arch == "gfx1201" else 2112
    plan = json.loads(args.plan.read_bytes())
    table = json.loads(args.routes.read_bytes())
    source = signature(Path(__file__).parent, args.plan, args.routes)
    assert plan and all(k.startswith(arch + "/") for k in plan)
    torch.manual_seed(args.seed)
    evict = torch.ones(64 << 20, device="cuda")
    matrices = list(weights(pitch, args.layers, args.weights, args.tp, args.rank))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        for key in sorted(plan, reverse=args.reverse):
            _, rows, stage = key.split("/")
            m = int(rows)
            assert bool(stage == "shared") == bool(args.phase != "screen")
            inputs = [
                (w.new_empty((m, 2048)).normal_(), w, g, d) for w, g, d in matrices
            ]
            if args.inputs is not None:
                from safetensors.torch import load_file

                assert args.tp == 1 and args.weights is not None
                data = load_file(str(args.inputs / (rows + ".safetensors")))
                assert data["x"].shape == (40, m, 2048)
                for i, (x, w, g, d) in enumerate(inputs):
                    x.copy_(data["x"][i])
                    assert torch.equal(
                        torch.stack(
                            [w[173, 119], w[721, 192], g[0, 7], d[89, 12]]
                        ).cpu(),
                        data["check"][i],
                    )
            x, w, g, d = inputs[0]
            raw = native(x, w, None)
            ref = method(raw)
            g0, v0 = raw.chunk(2, dim=1)
            early = torch.nn.functional.silu(g0) * v0
            late = (torch.nn.functional.silu(g0.float()) * v0.float()).bfloat16()
            h1, h2 = int((ref != early).sum()), int((ref != late).sum())
            correct, other = (h2, h1) if args.mode == "compiled" else (h1, h2)
            assert correct <= max(2, ref.numel() // 1000) and correct < other, (
                key,
                h1,
                h2,
            )
            choices = plan[key]
            assert choices
            if args.phase == "confirm":
                assert (
                    args.rounds % 24 == 0
                    and len(choices) == 1
                    and args.layers in (1, 40)
                )
            for offset in range(0, len(choices), args.chunk):
                specs = choices[offset : offset + args.chunk]
                prior, samples, calls = setup(
                    method, arch, table, m, args.tp, specs, stage, inputs
                )
                work = [capture(c, samples) for c in calls]
                errors = check(work)
                results = trial(
                    work, args.rounds, args.seed + m + offset, evict, args.layers
                )
                row = dict(
                    key=key,
                    tp=args.tp,
                    rank=args.rank,
                    mode=args.phase,
                    source_sha=source,
                    reverse=args.reverse,
                    seed=args.seed,
                    layers=args.layers,
                    weights=bool(args.weights),
                    actual=bool(args.inputs),
                    rounds=args.rounds,
                    activation=args.mode,
                    rounded_silu_differences=h1,
                    fp32_silu_differences=h2,
                    elements=ref.numel(),
                    control=prior,
                    specs=specs,
                    offset=offset,
                    errors=errors,
                    **results,
                )
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                duration = results["times"]["rotate" if args.layers > 1 else "read"]
                timings = list(map(median, duration))
                print(
                    key,
                    args.mode,
                    offset,
                    len(specs),
                    *(
                        round(us, 3)
                        for us in (*timings[:3], min(timings[3:]), max(errors))
                    ),
                    flush=True,
                )
                del work, samples, calls
            del inputs


def run(args):
    import torch
    from vllm.config import VllmConfig, CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul

    cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=3, custom_ops=["none" if args.mode == "compiled" else "all"]
        )
    )
    with (
        torch.inference_mode(),
        set_current_vllm_config(cfg),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        measure(args, SiluAndMul())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--routes", required=True, type=Path)
    p.add_argument("--tp", type=int, required=True, choices=(1, 2))
    p.add_argument("--rank", type=int, choices=(0, 1), default=0)
    p.add_argument("--phase", choices=("screen", "joint", "confirm"), default="screen")
    p.add_argument("--mode", choices=("hip", "compiled"), default="compiled")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--chunk", type=int, default=12)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--inputs", type=Path)
    run(p.parse_args())
