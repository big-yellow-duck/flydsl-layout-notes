"""Compare the complete 272-column down + injection projection on Qwen4."""

import argparse
import json
import signal
from hashlib import sha256
from pathlib import Path

import torch
from checkpoint import loaded
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

from hc_gated import bench as harness
from rdna_linear import ops

from .grid import ROOT, RUNS, read, route


def select(spec):
    if spec == "stock":
        return rocm_unquantized_gemm_impl
    if spec["kernel"] == "asym_down":
        from . import asym_down

        cfg = asym_down.Config(**{k: v for k, v in spec.items() if k != "kernel"})
        return lambda a, b: asym_down.matmul(a, b, cfg)
    if spec["kernel"] == "strip_down":
        from . import strip_down

        cfg = strip_down.Config(**{k: v for k, v in spec.items() if k != "kernel"})
        return lambda a, b: strip_down.matmul(a, b, cfg)
    if spec["kernel"] == "fold_down":
        from . import fold_down

        cfg = fold_down.Config(**{k: v for k, v in spec.items() if k != "kernel"})
        return lambda a, b: fold_down.matmul(a, b, cfg)
    op, cfg = ops.resolve(spec)
    return lambda a, b: op(a, b, cfg)


def inputs(m, weights, n):
    ids = [80 * i // n for i in range(n)]
    with safe_open(str(RUNS / "hc_inputs" / f"{m}.safetensors"), framework="pt") as f:
        x = f.get_tensor("x")[ids].to("cuda")
        y = f.get_tensor("a")[ids].to("cuda")
    pairs = [(a, weights[i]) for a, i in zip(x.unbind(), ids, strict=True)]
    assert x.shape == (n, m, 8192) and y.shape == (n, m, 256)
    assert all(a.stride() == (8192, 1) and b.stride() == (8256, 1) for a, b in pairs)
    return pairs, y.float()


def capture(pairs, spec):
    fn = select(spec)
    fn(*pairs[0])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        ys = [fn(a, b) for a, b in pairs]
    return g, ys


def check(pairs, graphs, gold):
    m = len(pairs[0][0])
    for g, ys in graphs:
        for y in ys:
            assert (
                y.shape == (m, 272) and y.dtype == torch.bfloat16 and y.is_contiguous()
            )
            y.fill_(float("nan"))
        g.replay()
    reference = torch.stack([a.float() @ b.float().T for a, b in pairs])
    stock = torch.stack(graphs[0][1]).float()

    def relative(x, ref):
        return float(
            ((x - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2)).clamp_min(1e-30)).max()
        )

    rows = []
    for idx, (_, ys) in enumerate(graphs):
        y = torch.stack(ys).float()
        assert not int(torch.count_nonzero(y[:, :, 260:])), (m, idx, "nonzero padding")
        fp = relative(y, reference)
        base = relative(y, stock)
        captured = relative(y[:, :, :256], gold)
        injected = float(
            (y[:, :, 256:260] - reference[:, :, 256:260]).norm()
            / reference[:, :, 256:260].norm().clamp_min(1e-30)
        )
        assert all(0 <= v < 0.006 for v in (fp, base, captured, injected)), (
            m,
            idx,
            fp,
            base,
            captured,
            injected,
        )
        rows.append([fp, base, captured, injected])
    return rows, int(torch.count_nonzero(stock[:, :, :256] != gold))


@torch.inference_mode()
def run(args):
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    if args.profile:
        assert args.hold
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(45)
    table = read(args.plan)
    digest = sha256()
    for mod in (__file__, ops.__file__, harness.__file__, ROOT / (args.plan + ".json")):
        digest.update(Path(mod).read_bytes())
    if "asym_down" in str(table):
        digest.update((ROOT / "asym_down.py").read_bytes())
    if "strip_down" in str(table):
        digest.update((ROOT / "strip_down.py").read_bytes())
        digest.update((ROOT.parents[1] / "lab1201/rdna_linear/local_k.py").read_bytes())
    if "fold_down" in str(table):
        digest.update((ROOT / "fold_down.py").read_bytes())
    torch.manual_seed(args.seed)
    keys = sorted(table, key=lambda s: int(s.split("/")[1]), reverse=args.reverse)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        set_current_vllm_config(VllmConfig()),
        (ROOT / (args.tag + ".jsonl")).open("x") as out,
    ):
        weights = loaded(155, "cuda")
        evict = torch.randn(32 << 20, device="cuda")
        for n, key in enumerate(keys):
            if args.profile:
                signal.alarm(45)
            m = int(key.split("/")[1])
            assert key == route(m)
            count = 1 if args.profile else 80 if args.hold or m <= 8 else 16
            pairs, gold = inputs(m, weights, count)
            if args.hold:
                row = table[key]
                specs = ["stock", row["current"], row["current"], row["candidate"]]
            else:
                specs = ["stock", "stock", *table[key]]
            graphs = [capture(pairs, s) for s in specs]
            errors, changed = check(pairs, graphs, gold)
            i = int(args.hold)
            assert all(
                torch.equal(a, b)
                for a, b in zip(graphs[i][1], graphs[i + 1][1], strict=True)
            )
            stats = (
                harness.profile(graphs, n)
                if args.profile
                else harness.trial(
                    graphs, 24 if args.hold else 12, args.seed + n, evict, count
                )
            )
            rec = dict(
                key=key,
                m=m,
                n=n,
                specs=specs,
                seed=args.seed,
                reverse=args.reverse,
                copies=count,
                source=digest.hexdigest(),
                errors=errors,
                stock_different=changed,
                **stats,
            )
            print(json.dumps(rec, separators=(",", ":")), file=out, flush=True)
            print(m, len(specs), count, changed, max(e[0] for e in errors), flush=True)
            del graphs, pairs, gold
    if args.profile:
        signal.alarm(0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("plan")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--profile", action="store_true")
    run(p.parse_args())
