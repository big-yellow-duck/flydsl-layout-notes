"""Two-stage Qwen4 shared expert. Use frozen controls and disjoint output buffers."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from statistics import median
import torch
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as native
from hc_gated.bench import trial
from .kernels import Tile, project
from . import packed


def down_config(v):
    return packed.Packed(**v) if "lanes" in v else Tile(**v)


def down_project(h, d, g, c):
    if isinstance(c, packed.Packed):
        return packed.project((h, d, g), c)
    return project(False, (h, d, g), c)


def checkpoint(root):
    idx = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    suffix = "layers.0.mlp.shared_expert_gate.weight"
    (prefix,) = [
        key[: -len(suffix)] for key in idx if key.endswith(suffix) and "mtp" not in key
    ]

    def load(layer, key):
        name = f"{prefix}layers.{layer}.mlp.{key}.weight"
        with safe_open(root / idx[name], framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
            assert t.dtype == torch.bfloat16
            return t.to("cuda")

    return load


def weights(pitch, n, root, tp=1, rank=0):
    load = checkpoint(root) if root else None

    def weight(i, key, rows, k):
        if load:
            return load(i, key)
        return torch.empty((rows, k), device="cuda", dtype=torch.bfloat16).normal_(
            std=k**-0.5
        )

    for i in range(n):
        g = weight(i, "shared_expert.gate_proj", 512, 2048)
        u = weight(i, "shared_expert.up_proj", 512, 2048)
        s = weight(i, "shared_expert_gate", 1, 2048)
        d = weight(i, "shared_expert.down_proj", 2048, 512)
        assert g.shape == u.shape == (512, 2048) and d.shape == (2048, 512)
        assert d.stride() == (512, 1) and s.shape == (1, 2048)

        if tp == 2:
            sl = slice(rank * 256, (rank + 1) * 256)
            g = g[sl]
            u = u[sl]
            d = d[:, sl].contiguous()

        def padded(t):
            b = t.new_full((len(t), pitch), float("nan"))[:, :2048]
            return b.copy_(t)

        yield padded(torch.cat([g, u])), padded(s), d


def ordinary(x, w, g, gemm=native):
    raw = gemm(x, w, None)
    h = x.new_empty((len(x), len(w) // 2))
    torch.ops._C.silu_and_mul(h, raw)
    return h, torch.sigmoid(native(x, g, None))


def independent(table, arch, m, n, k, s):
    spec = table.get(f"{arch}/{m}/{n}/{k}/{s}")
    if spec is None:
        return None, native
    fn, c = import_module(f"lab{arch[3:]}.rdna_linear.ops").resolve(spec)
    return spec, lambda x, w, bias: fn(x, w, c)


def capture(fn, inputs):
    fn(*inputs[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = [fn(*args) for args in inputs]
    return graph, output


def tup(result):
    return result if isinstance(result, tuple) else (result,)


def check(work):
    for graph, outputs in work:
        for row in outputs:
            for y in tup(row):
                y.fill_(float("nan"))
        graph.replay()
    errors = []
    ref = work[0][1]
    for _, outputs in work:
        diffs = []
        for a, b in zip(ref, outputs, strict=True):
            for x, y in zip(tup(a), tup(b), strict=True):
                assert (
                    x.shape == y.shape
                    and y.dtype == torch.bfloat16
                    and y.is_contiguous()
                )
                diffs.append(
                    (x.float() - y.float()).norm() / x.float().norm().clamp_min(1.0e-12)
                )
        stats = torch.stack(diffs)
        worst = float(stats.amax().item())
        if not 0 <= worst < 0.008:
            raise ValueError(
                f"Shared expert numerical check failed: {worst} at {int(stats.argmax())}"
            )
        errors.append(worst)
    return errors


def form(key, mode, specs, data, table):
    arch, s, phase = key.split("/")
    m = int(s)
    pitch = data[0][1].stride(0)
    width = len(data[0][1]) // 2
    prior_u, up = independent(table, arch, m, 2 * width, 2048, pitch)
    prior_d, down = independent(table, arch, m, 2048, width, width)
    if mode == "screen":
        if phase == "up":
            controls = [ordinary, lambda x, w, g: ordinary(x, w, g, up)]
            trials = [
                lambda x, w, g, c=Tile(**v): project(True, (x, w, g), c) for v in specs
            ]
            return [r[:3] for r in data], controls + trials, prior_u

        controls = [
            lambda h, d, g: native(h, d, None) * g,
            lambda h, d, g: down(h, d, None) * g,
        ]
        trials = [
            lambda h, d, g, c=down_config(v): down_project(h, d, g, c) for v in specs
        ]
        inputs = []
        for x, w, g, d in data:
            h, sc = ordinary(x, w, g)
            inputs.append((h, d, sc))
        return inputs, controls + trials, prior_d

    def stock(x, w, g, d):
        u = native(x, w, None)
        h = x.new_empty((m, width))
        torch.ops._C.silu_and_mul(h, u)
        y = native(h, d, None)
        return torch.sigmoid(native(x, g, None)) * y

    def single(x, w, g, d):
        u = up(x, w, None)
        h = x.new_empty((m, width))
        torch.ops._C.silu_and_mul(h, u)
        y = down(h, d, None)
        return torch.sigmoid(native(x, g, None)) * y

    def wrap(s):
        uc = Tile(**s["up"]) if s.get("up") else None
        dc = down_config(s["down"]) if s.get("down") else None

        def apply(x, w, g, d):
            h, sc = project(True, (x, w, g), uc) if uc else ordinary(x, w, g, up)
            return down_project(h, d, sc, dc) if dc else down(h, d, None) * sc

        return apply

    controls = [stock, single] if mode == "challenge" else [stock, stock, single]
    return data, controls + [wrap(s) for s in specs], [prior_u, prior_d]


def run(args):
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    pitch = 2048 if arch == "gfx1201" else 2112
    torch.manual_seed(args.seed)
    plan = json.loads(args.plan.read_bytes())
    table = json.loads(args.routes.read_bytes())
    assert plan and all(k.startswith(arch + "/") for k in plan)
    evict = torch.ones(64 << 20, device="cuda")
    h = sha256()
    for path in (
        Path(__file__),
        Path(__file__).with_name("kernels.py"),
        Path(__file__).with_name("packed.py"),
        args.plan,
        args.routes,
    ):
        h.update(path.read_bytes())
    source = h.hexdigest()
    mat = list(weights(pitch, args.layers, args.weights, args.tp, args.rank))
    with args.out.open("x") as f:
        for key in sorted(plan, reverse=args.reverse):
            _, r, phase = key.split("/")
            m = int(r)
            examples = [(w.new_empty((m, 2048)).normal_(), w, g, d) for w, g, d in mat]
            if args.inputs:
                from safetensors.torch import load_file

                data = load_file(str(args.inputs / (r + ".safetensors")))
                assert data["x"].shape == (40, m, 2048)
                for i, (x, w, g, d) in enumerate(examples):
                    x.copy_(data["x"][i])
                    assert torch.equal(
                        torch.stack(
                            [w[173, 119], w[721, 192], g[0, 7], d[89, 12]]
                        ).cpu(),
                        data["check"][i],
                    )
            choices = plan[key]
            assert choices
            if args.mode == "challenge":
                assert len(choices) == 2 and args.rounds % 24 == 0 and args.chunk >= 2
            if args.mode == "confirm":
                assert len(choices) == 1 and args.rounds % 24 == 0
            for j in range(0, len(choices), args.chunk):
                subset = choices[j : j + args.chunk]
                inputs, calls, prior = form(key, args.mode, subset, examples, table)
                work = [capture(fn, inputs) for fn in calls]
                errors = check(work)
                if args.mode in ("joint", "confirm"):
                    assert errors[1] == 0
                results = trial(
                    work, args.rounds, args.seed + j + m, evict, args.layers
                )
                row = dict(
                    key=key,
                    tp=args.tp,
                    rank=args.rank,
                    specs=subset,
                    control=prior,
                    mode=args.mode,
                    source_sha=source,
                    file_sha={
                        p.name: sha256(p.read_bytes()).hexdigest()
                        for p in (
                            Path(__file__),
                            Path(__file__).with_name("kernels.py"),
                            Path(__file__).with_name("packed.py"),
                            args.plan,
                            args.routes,
                        )
                    },
                    reverse=args.reverse,
                    seed=args.seed,
                    layers=args.layers,
                    weights=bool(args.weights),
                    actual=bool(args.inputs),
                    rounds=args.rounds,
                    errors=errors,
                    **results,
                )
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                t = [
                    median(v)
                    for v in results["times"].get(
                        "rotate", results["times"].get("read")
                    )
                ]
                print(
                    key,
                    j,
                    len(choices),
                    round(t[0], 2),
                    round(t[1 if args.mode in ("screen", "challenge") else 2], 2),
                    round(
                        min(t[2 if args.mode in ("screen", "challenge") else 3 :]), 2
                    ),
                    round(max(errors), 6),
                    flush=True,
                )
                del work


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--mode", choices=("screen", "joint", "challenge", "confirm"), default="screen"
    )
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--chunk", type=int, default=12)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    p.add_argument("--rank", type=int, choices=(0, 1), default=0)
    a = p.parse_args()
    assert a.rank < a.tp and (not a.inputs or a.tp == 1)
    assert 1 <= a.layers <= 40 and (not a.inputs or a.weights)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a)
