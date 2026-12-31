"""Independent held-out comparisons with the actual compiled vLLM native SwiGLU."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

from hc_gated.review import save


def freeze(table, arch, tp):
    pitch = 2048 if arch == "gfx1201" else 2112
    return {
        f"{arch}/{m}/shared": [table[f"{arch}/{m}/{1024 // tp}/2048/{pitch}"]]
        for m in range(1, 9)
        if f"{arch}/{m}/{1024 // tp}/2048/{pitch}" in table
    }


def signature(root, plan, controls):
    h = sha256()
    for path in (
        root / "compiled.py",
        root / "bench.py",
        root / "kernels.py",
        root / "packed.py",
        plan,
        controls,
    ):
        h.update(path.read_bytes())
    return h.hexdigest()


def run(args):
    import torch
    from vllm.config import VllmConfig, CompilationConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul
    from integration.shared import _activation_mode
    from .bench import (
        weights,
        independent,
        capture,
        check,
        native,
        down_config,
        down_project,
        trial,
    )
    from .kernels import Tile, checked, parameters

    assert args.rank < args.tp and args.rounds % 24 == 0 and args.rounds > 0
    plan = json.loads(args.plan.read_bytes())
    control = json.loads(args.routes.read_bytes())
    source = signature(Path(__file__).parent, args.plan, args.routes)
    config = VllmConfig(
        compilation_config=CompilationConfig(mode=3, custom_ops=["none"])
    )
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    pitch = 2048 if arch == "gfx1201" else 2112
    width = 512 // args.tp
    with (
        torch.inference_mode(),
        set_current_vllm_config(config),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        torch.manual_seed(args.seed)
        evict = torch.ones(64 << 20, device="cuda")
        mat = list(weights(pitch, args.layers, args.weights, args.tp, args.rank))
        act = SiluAndMul()
        assert _activation_mode(act) == "compiled"
        with args.out.open("x") as f:
            for key in sorted(plan, reverse=args.reverse):
                isa, s, kind = key.split("/")
                assert isa == arch and kind == "shared"
                m = int(s)
                (spec,) = plan[key]
                assert spec["up"]
                up = parameters(
                    m, True, Tile(**spec["up"]), width, fused_activation=True
                )
                down = down_config(spec["down"]) if spec["down"] else None
                u, a = independent(control, arch, m, 2 * width, 2048, pitch)
                b, z = independent(control, arch, m, 2048, width, width)
                inputs = [
                    (w.new_empty((m, 2048)).normal_(), w, g, d) for w, g, d in mat
                ]

                def base(x, w, g, d):
                    h = act(native(x, w, None))
                    y = native(h, d, None)
                    return torch.sigmoid(native(x, g, None)) * y

                def prior(x, w, g, d):
                    h = act(a(x, w, None))
                    y = z(h, d, None)
                    return torch.sigmoid(native(x, g, None)) * y

                def selected(x, w, g, d):
                    h, scale = checked(True, (x, w, g), up)
                    return (
                        down_project(h, d, scale, down)
                        if down
                        else scale * z(h, d, None)
                    )

                raw = native(inputs[0][0], inputs[0][1], None)
                ref = act(raw)
                gate, val = raw.chunk(2, dim=-1)
                fp32 = (torch.nn.functional.silu(gate.float()) * val.float()).bfloat16()
                bf16 = torch.nn.functional.silu(gate) * val
                h1 = int((ref != bf16).sum())
                h2 = int((ref != fp32).sum())
                assert h2 <= max(2, int(0.001 * ref.numel())) and h2 < h1, (key, h1, h2)
                work = [capture(fn, inputs) for fn in (base, base, prior, selected)]
                errors = check(work)
                stats = trial(work, args.rounds, args.seed + m, evict, args.layers)
                row = dict(
                    key=key,
                    tp=args.tp,
                    rank=args.rank,
                    specs=[spec],
                    control=[u, b],
                    mode="confirm",
                    source_sha=source,
                    reverse=args.reverse,
                    seed=args.seed,
                    layers=args.layers,
                    weights=bool(args.weights),
                    actual=False,
                    rounds=args.rounds,
                    errors=errors,
                    activation="compiled",
                    rounded_silu_differences=h1,
                    fp32_silu_differences=h2,
                    elements=ref.numel(),
                    **stats,
                )
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(key, h1, h2, max(errors), flush=True)
                del work


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--table", type=Path)
    p.add_argument("--arch")
    p.add_argument("--plan", type=Path)
    p.add_argument("--routes", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--layers", type=int, choices=(1, 40))
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--tp", type=int, choices=(1, 2), required=True)
    p.add_argument("--rank", type=int, choices=(0, 1), default=0)
    a = p.parse_args()
    if a.table:
        save(a.out, freeze(json.loads(a.table.read_bytes()), a.arch, a.tp))
    else:
        run(a)
