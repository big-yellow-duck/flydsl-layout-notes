"""Measure a single [E,256] gate table and test in-place updates after capture."""

import time

import torch
from common import capture, error, measure

import direct
from cases import ROOT, layouts, problem, routes, verify, whole
from palettes import prepare_gate_palette
from placements import run
from recheck_tables import judge


def rebuilding(case, native, tables):
    x, banks, weights, ids, act, *_ = case
    mid = x.new_empty((ids.numel(), banks[0][1].shape[-1] * 2))
    workspace = {"mid": mid}
    outputs = x.new_empty((len(banks), *x.shape))

    def call():
        for j, b in enumerate(banks):
            tab = prepare_gate_palette(b[-2], out=tables[j])
            direct.moe_nvfp4(
                x,
                *b,
                weights,
                ids,
                config=native,
                palette=tab,
                out=outputs[j],
                workspace=workspace,
                activation=act,
            )

    return capture(call), outputs, workspace


def compare_changed(case, tables, graphs, oracle):
    """A stale table must become visibly wrong, then match an in-place rebuild."""
    x, banks, weights, ids, act, *_ = case
    old = [b[-2].clone() for b in banks]
    before = [t.entries.data_ptr() for t in tables]
    graph, out, _ = graphs["cached"]
    graph.replay()
    baseline = out.clone()
    for b in banks:
        b[-2].mul_(1.0625)
    graph.replay()
    assert torch.equal(out, baseline)
    expected = oracle.reference(x, *banks[0], weights, ids, activation=act)
    changed = int(torch.count_nonzero(expected != baseline[0]))
    assert changed
    for tab, b in zip(tables, banks, strict=True):
        prepare_gate_palette(b[-2], out=tab)
    checks = {}
    for name in ("original", "native", "cached", "fresh"):
        g, result, _ = graphs[name]
        result.fill_(float("nan"))
        g.replay()
        checks[name] = error(result, expected.expand_as(result))
    assert torch.equal(out, graphs["fresh"][1])
    for b, saved, tab in zip(banks, old, tables, strict=True):
        b[-2].copy_(saved)
        prepare_gate_palette(b[-2], out=tab)
    assert before == [t.entries.data_ptr() for t in tables]
    graph.replay()
    assert torch.equal(out, baseline)
    return {"changed": changed, "reloaded": checks, "restored": True}


def setup(factor, tab, args):
    graph = capture(lambda: prepare_gate_palette(factor, out=tab))
    times = measure({"build": graph}, args.rounds, target_us=args.batch, warmup_us=8000)
    wall = []
    for _ in range(args.rounds):
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        created = prepare_gate_palette(factor)
        torch.cuda.synchronize()
        wall.append((time.perf_counter_ns() - begin) * 1e-3)
    torch.testing.assert_close(
        tab.entries, created.entries, rtol=0, atol=0, equal_nan=True
    )
    return {
        "replay_us": times["build"],
        "synchronized_us": wall,
        "bytes": tab.entries.nbytes,
    }


def evaluate(label, args, source, oracle):
    model, case, trace = problem(label, args.mib)
    x, banks, _, _, _, counts, seed = case
    native, control, tuned = layouts(model, len(x))
    targets = routes(case, oracle)
    tables = [prepare_gate_palette(b[-2]) for b in banks]
    creation = setup(banks[0][-2], tables[0], args)
    captures = []
    series = {}
    for iteration, order in enumerate(
        (
            ("original", "native", "cached", "fresh"),
            ("fresh", "cached", "native", "original"),
            ("cached", "original", "fresh", "native"),
        )
    ):
        graphs = {}
        for name in order:
            if name == "original":
                graphs[name] = whole(model, case, source.Plan(*control), source=source)
            elif name == "fresh":
                graphs[name] = rebuilding(case, native, tables)
            else:
                graphs[name] = whole(
                    model, case, native, tables if name == "cached" else None
                )
        stats = {}
        stats["native"], ref = verify(graphs["native"], case, targets)
        stats["original"], _ = verify(graphs["original"], case, targets, against=ref)
        stats["cached"], cached = verify(graphs["cached"], case, targets, against=ref)
        stats["fresh"], fresh = verify(graphs["fresh"], case, targets, against=ref)
        assert all(torch.equal(cached[k], fresh[k]) for k in targets)
        captures.append(stats)
        if iteration == 0:
            updates = compare_changed(case, tables, graphs, oracle)
        times = measure(
            {k: v[0] for k, v in graphs.items()},
            args.rounds,
            target_us=args.batch,
            copies=len(banks),
            warmup_us=18000,
        )
        for k, samples in times.items():
            series.setdefault(k, []).append(samples)
    tests = {
        k: {c: judge(series[c], series[k]) for c in ("native", "original")}
        for k in ("cached", "fresh")
    }
    wins = {
        k: all(v["confirmed"] for v in pairs.values()) for k, pairs in tests.items()
    }
    info = tests["cached"]["original"]
    print(
        label,
        "cached" if wins["cached"] else "inline",
        f"{info['old_us']:.3f} {info['new_us']:.3f} {info['saved_pct']:+.3f}%",
        info["wins"],
        "fresh",
        wins["fresh"],
        flush=True,
    )
    return {
        "label": label,
        "model": model,
        "m": len(x),
        "seed": seed,
        "trace": trace,
        "counts": counts,
        "copies": len(banks),
        "native": native,
        "bucket": tuned,
        "original": control,
        "checks": captures,
        "update": updates,
        "setup": creation,
        "us": series,
        "pairs": tests,
        "wins": wins,
    }


if __name__ == "__main__":
    run(__doc__, __file__, evaluate, (ROOT / "recheck_tables.py",))
