"""Isolate exact-window reduction order in a repeated sparse Octave graph.

All valid hits resolve to the BF16 shadow tables. The zeroed packed
cache is excluded by tag matching. We compare the complete output, the
window split before reduction, and the other splits. No model weights.
"""

import argparse
import csv
import ctypes
from pathlib import Path
import random
import statistics
import torch

ROOT = Path(__file__).parent / "runs"


def op(name):
    import vllm._C_stable_libtorch  # noqa: F401

    if name == "stock":
        return torch.ops._C.octave_decode_sparse
    torch.ops.load_library(str(ROOT / "window" / f"{name}.so"))
    return getattr(torch.ops, "lab_octave_" + name).octave_decode_sparse


def args_for(batch):
    b = batch
    q = torch.randn((b, 16, 256), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cache = torch.zeros((16, 2, 16, 196), device="cuda", dtype=torch.uint8)
    table = torch.arange(16, device="cuda", dtype=torch.int32).view(1, 16)
    req = torch.zeros((b,), device="cuda", dtype=torch.int32)
    ids = torch.full((b, 2051), -1, dtype=torch.int32, device="cuda")
    mid = torch.zeros((b, 16, 32, 258), device="cuda", dtype=torch.float32)
    signs = torch.randint(0, 1 << 30, (8,), device="cuda", dtype=torch.int32)
    pos = torch.full_like(req, 31)
    data = torch.randn((256, 2, 512), device="cuda", dtype=q.dtype)
    tags = torch.arange(256, device="cuda", dtype=torch.int32)
    return (
        out,
        q,
        cache,
        table,
        req,
        ids,
        mid,
        signs,
        signs,
        1 / 16,
        32,
        19,
        pos,
        data,
        tags,
        data.clone(),
        tags.clone(),
    )


def setup(x, pos, kind):
    ids = x[5]
    x[12].fill_(pos)
    hits = [i for i in range(pos + 1) if i < 4 or pos - i < 64]
    if kind == "duplicate":
        hits = hits + hits[:20]
    if kind == "scatter":
        rng = random.Random(7)
        rng.shuffle(hits)
        cols = sorted(rng.sample(range(2051), len(hits)))
    else:
        cols = list(range(len(hits)))
    ids.fill_(-1)
    ids[:, torch.tensor(cols, device="cuda")] = torch.tensor(
        hits, dtype=torch.int32, device="cuda"
    )
    values = x[13][hits]
    q = x[1].view(-1, 2, 8, 256).float()
    scores = torch.einsum("bhqd,thd->bhqt", q, values[:, :, :256].float()) / 16
    return torch.einsum(
        "bhqt,thd->bhqd", scores.softmax(-1), values[:, :, 256:].float()
    ).flatten(1, 2)


def collect(g, x, repeats):
    results = []
    for _ in range(repeats):
        g.replay()
        results.append(
            (
                x[0].clone(),
                x[6][:, :, -1].clone(),
                x[6][:, :, :-1].count_nonzero(dim=-1),
            )
        )
    return [torch.stack(y) for y in zip(*results)]


def run(b, ops, a, prof):
    x = args_for(b)
    graphs = {}
    for name, call in ops.items():
        for _ in range(5):
            call(*x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            call(*x)
        graphs[name] = g
    settings = [(p, "dense") for p in a.positions] + [
        (63, "scatter"),
        (127, "duplicate"),
    ]
    rng = random.Random(300 + b)
    for p, kind in settings:
        ref = setup(x, p, kind)
        measurements = {}
        for name, g in graphs.items():
            out, mid, other = collect(g, x, a.repeats)
            assert torch.isfinite(out).all() and torch.isfinite(mid).all()
            assert (other == other[:1]).all()
            torch.testing.assert_close(out[0].float(), ref, atol=0.008, rtol=0.0079)
            measurements[name] = dict(
                batch=b,
                position=p,
                pattern=kind,
                name=name,
                trials=a.repeats,
                change_mid=int((mid != mid[:1]).flatten(1).any(1).sum()),
                change_out=int((out != out[:1]).flatten(1).any(1).sum()),
                max_delta=float((out.float() - out[:1].float()).abs().max()),
                max_ref=float((out[0].float() - ref).abs().max()),
            )
            if name == "stock":
                baseline = out[0]
            if name == "rank":
                canonical = out[0].clone(), mid[0].clone()
            elif name == "wave" and "rank" in measurements:
                assert torch.equal(out[0], canonical[0]) and torch.equal(
                    mid[0], canonical[1]
                )
            r = measurements[name]
            r["mismatch"] = int((baseline != out[0]).sum())
            r["vs_stock"] = float((out[0].float() - baseline.float()).abs().max())
            if name not in {"stock", "control"}:
                assert not r["change_mid"] and not r["change_out"], r
            if p < 32 and kind == "dense":
                assert not r["mismatch"], r
        times = {name: [] for name in ops}
        for _ in range(a.rounds):
            names = list(graphs)
            rng.shuffle(names)
            for name in names:
                g = graphs[name]
                from graph_events import sample

                g.replay()
                times[name].append(sample(g, 24))
        for name, g in graphs.items():
            r = measurements[name]
            r["median_us"] = statistics.median(times[name])
            if prof is not None:
                torch.cuda.synchronize()
                prof.roctxProfilerResume(0)
                prof.roctxRangePushA(f"window/{b}/{p}/{kind}/{name}".encode())
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                prof.roctxRangePop()
                prof.roctxProfilerPause(0)
            yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--variants", nargs="+", default=["control", "rank"])
    ap.add_argument(
        "--positions",
        type=int,
        nargs="+",
        default=[15, 30, 31, 32, 33, 47, 62, 63, 64, 67, 127],
    )
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=17)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    ops = {k: op(k) for k in ["stock"] + a.variants}
    torch.manual_seed(334375)
    torch.set_num_threads(1)
    prof = ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if a.profile else None
    writer = None
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (ROOT / (a.tag + ".csv")).open("x") as f,
    ):
        for b in a.batches:
            for r in run(b, ops, a, prof):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
                print(
                    *(
                        r[k]
                        for k in (
                            "batch",
                            "position",
                            "pattern",
                            "name",
                            "change_mid",
                            "change_out",
                            "median_us",
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
