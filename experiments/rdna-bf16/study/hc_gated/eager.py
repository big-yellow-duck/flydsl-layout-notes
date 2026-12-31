"""Hold out complete HC eager calls, including the real worker's Python and torch op.

One control calls the unmodified ReplicatedLinear. The second stock call detects
time drift. The other control invokes the independent kernel directly without
a module/registration toll. The worker candidate must beat all three.
"""

from contextlib import contextmanager
from hashlib import sha256
import argparse, json
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

from integration import hc
from .plans import parse, resolve
from .bench import (
    load_weights,
    operands,
    isolated,
    hc_silu,
    hc_gate_mix,
    check,
    trial,
    profile,
)


def layer(b):
    up = ReplicatedLinear.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(up)
    up.weight = torch.nn.Parameter(b, requires_grad=False)
    up.quant_method = UnquantizedLinearMethod()
    up.bias = None
    up.tp_size = 1
    up.skip_bias_add = False
    up.return_bias = False
    assert hc.eligible(up)
    return up


class Calls:
    def __init__(self, fn, inputs):
        self.fn = fn
        self.inputs = inputs
        self.outputs = []
        self.replay()

    def replay(self):
        self.outputs[:] = [self.fn(a, b, x, up) for a, b, x, up in self.inputs]


@contextmanager
def registered(arch, plan, cached=False):
    def reject(*a):
        raise RuntimeError("Eager approval unexpectedly fell back")

    routes = {}
    for k, spec in plan.items():
        a, m, pitch = parse(k)
        assert a == arch
        routes[m, 8192, 256, pitch] = resolve(spec)
    if cached:
        from .validated import bind

        _, routes = bind(torch.device("cuda", 0), {}, routes)
    worker = hc.HCDispatcher(
        torch.device("cuda", 0),
        arch,
        {},
        routes,
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=lambda: True,
        fallback=reject,
    )
    lib = hc.register(worker)
    assert lib is not None and hc.NAME not in hc._direct_ops
    hc._direct_ops[hc.NAME] = getattr(torch.ops.rdna_flydsl_bf16, hc.NAME)
    try:
        yield
    finally:
        hc._direct_ops.pop(hc.NAME)
        del lib


def methods(arch, m, prior, group, trace):
    inputs = [(a, b, x, layer(b)) for a, b, x in group]
    native = arch == "gfx1151" and m in (1, 2, 4)
    ctrl = isolated(arch, m, prior)

    def stock(a, b, x, up):
        if native:
            return ctrl(a, b, x)
        return hc_gate_mix(x, up(hc_silu(a, 4)), 4)

    def separate(a, b, x, up):
        return ctrl(a, b, x)

    def selected(a, b, x, up):
        y = hc.project(x, a, up, 4, native)
        if y is None:
            raise RuntimeError("Unexpected eager layer bypass")
        return y

    result = []
    for op in (
        [stock, separate, selected] if trace else [stock, stock, separate, selected]
    ):
        calls = Calls(op, inputs)
        result.append((calls, calls.outputs))
    return result


def run(args):
    device = torch.cuda.get_device_properties(0)
    arch = device.gcnArchName.split(":")[0]
    assert args.rounds % 24 == 0 and args.rounds >= 24
    assert not (args.rotate and args.profile)
    plan = json.loads(args.plan.read_bytes())
    selectors = json.loads(args.routes.read_bytes())
    assert plan
    weights = load_weights(args.weights) if args.weights else None
    assert not args.inputs or weights
    fingerprint = sha256()
    base = Path(__file__)
    for file in (
        args.plan,
        args.routes,
        base,
        base.with_name("bench.py"),
        base.with_name("dot.py"),
        base.with_name("wmma.py"),
        Path(hc.__file__),
    ):
        fingerprint.update(file.read_bytes())
    if args.cached:
        fingerprint.update(base.with_name("validated.py").read_bytes())
    for kernel in ("split", "subwave"):
        if any(s["kernel"] == kernel for s in plan.values()):
            fingerprint.update(base.with_name(kernel + ".py").read_bytes())
    sig = fingerprint.hexdigest()
    evict = torch.ones(64 << 20, device="cuda")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if args.out.exists():
        assert not args.profile
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            assert (
                row["source_sha"] == sig
                and row["seed"] == args.seed
                and row["reverse"] == args.reverse
                and row["rotate"] == args.rotate
                and row["rounds"] == args.rounds
            )
            assert row["key"] not in seen
            seen.add(row["key"])
    with registered(arch, plan, args.cached), args.out.open("a") as f:
        for i, key in enumerate(
            sorted(plan, key=lambda k: parse(k)[1:], reverse=args.reverse)
        ):
            if key in seen:
                continue
            target, m, pitch = parse(key)
            assert target == arch
            torch.manual_seed(args.seed + m * 97 + pitch)
            count = 1
            if args.rotate:
                assert pitch == 272
                count = min(80, max(8, 131072 // m))
            actual = (
                args.inputs
                if args.inputs and (args.inputs / f"{m}.safetensors").is_file()
                else None
            )
            data = operands(m, pitch, count, weights, actual)
            prior = (
                None
                if arch == "gfx1151" and m in (1, 2, 4)
                else selectors.get(f"{arch}/{m}/8192/256/256")
            )
            calls = methods(arch, m, prior, data, args.profile)
            errors = check(data, calls, True, not weights)
            metrics = (
                profile(calls, i)
                if args.profile
                else trial(calls, args.rounds, args.seed + m, evict, count)
            )
            row = dict(
                key=key,
                mode="eager",
                idx=i,
                chunk=0,
                source_sha=sig,
                device=device.name,
                weights=bool(weights),
                actual=bool(actual),
                rotate=args.rotate,
                layers=count,
                rounds=args.rounds,
                reverse=args.reverse,
                aa=not args.profile,
                seed=args.seed,
                specs=[plan[key]],
                independent=prior,
                errors=errors,
                **metrics,
            )
            print(
                json.dumps(row, separators=(",", ":"), allow_nan=False),
                file=f,
                flush=True,
            )
            print(
                key,
                count,
                "actual",
                bool(actual),
                max(t[1] for t in errors),
                flush=True,
            )
            del data, calls


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--routes", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--cached", action="store_true")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(ap.parse_args())
