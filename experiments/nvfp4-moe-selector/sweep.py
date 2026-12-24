"""Compare vLLM schedules with the same checkpoint, routes, scratch and output."""

import argparse
import hashlib
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from measure import HERE, bench, inputs, torch


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def backend(module):
    return {
        p.name: digest(p) for p in sorted(Path(module.__file__).parent.glob("*.py"))
    }


@contextmanager
def preset(module, name):
    # Restrict the override to the experiment process. Both allocation and
    # launch must see the same plan, including the GPU histogram layout.
    if not name:
        yield
        return
    ws = sys.modules[module.__package__ + ".workspace"]
    original = ws.select_schedule
    ws.select_schedule = lambda *args: module.Schedule[name]
    ws._workspace_plan.cache_clear()
    try:
        yield
    finally:
        ws.select_schedule = original
        ws._workspace_plan.cache_clear()


def layout(module, plan, shape):
    """Describe the work actually launched, including same-schedule changes."""
    m, k, e, h, i = shape
    schedule = plan.schedule.name
    if hasattr(plan, "gate_rows"):
        gate = plan.gate_rows
    elif schedule == "LONG":
        gate = module.gate_rows(m * k, e)
    else:
        gate = 4 if schedule in ("BATCHED", "MIXED") else 0

    if hasattr(plan, "gate_dot"):
        gate_dot, down_dot = plan.gate_dot, plan.down_dot
    else:
        config = sys.modules[module.__package__ + ".config"]
        gate_dot, down_dot = config.dot_layout(h, True), config.dot_layout(i, False)
    direct = schedule in ("DIRECT", "STRIPS")
    return {
        "schedule": schedule,
        "gate_dot": gate_dot if direct or schedule in ("BATCHED", "MIXED") else None,
        "down_dot": down_dot if direct else None,
        "rows": plan.rows,
        "gate_rows": gate,
        "wave_tail": any(name == "short_gate" for name, *_ in plan.metadata),
    }


def candidates(m):
    names = ["MEDIUM", "LONG"]
    if m <= 4096:
        names.append("MIXED")
    if m <= 1024:
        names.append("BATCHED")
    if m <= 128:
        names.extend(("DIRECT", "STRIPS"))
    return names


@torch.inference_mode()
def compare(
    model,
    m,
    variants,
    rounds,
    seed_offset=0,
    routing=None,
    replay=False,
    independent=False,
    stress=False,
):
    h, i, e, k = bench.SHAPES[model]
    x, banks, wt, ids, act, counts, seed = inputs(model, m, seed_offset, routing)
    shape = (m, k, e, h, i)
    out = torch.empty_like(x)
    variants = dict(variants)
    plans = {}
    for label, (module, name) in variants.items():
        with preset(module, name):
            plans[label] = module.workspace_plan(*shape)

    # Use the beginning of the same buffers for every schedule.
    def allocate(sizes):
        return [x.new_empty(size) for size in sizes]

    pool = allocate(
        [
            max(math.prod(s) for s in shapes)
            for shapes in zip(*(p.shapes for p in plans.values()))
        ]
    )
    original = ids.clone()
    states = [original]
    if replay:
        other = ids.roll(1, 1)
        other[:, 0], other[:, 1] = -1, e
        other[:, 2] = other[:, 3]
        other[:, 4] = (other[:, 4] + 17) % e
        states = [other, original]
    if stress:
        # Degenerate routing and near-capacity descriptor lists. Restore the
        # natural routing last, before checking counts and timing either graph.
        packed = torch.arange(m * k, device=ids.device, dtype=ids.dtype)
        packed.clamp_(max=e - 1)
        states = [
            torch.full_like(ids, -1),
            torch.zeros_like(ids),
            packed.view_as(ids),
            *states,
        ]
    graphs, scratch, errors, totals = {}, {}, {}, {}
    relative = {}
    references = []
    for label, (module, name) in variants.items():
        plan = plans[label]
        buffers = scratch[label] = (
            allocate(plan.shapes)
            if independent
            else [base[: math.prod(s)].view(s) for base, s in zip(pool, plan.shapes)]
        )

        def run(module=module, buffers=buffers):
            for bank in banks:
                module.moe_nvfp4(x, *bank, wt, ids, out, *buffers, **act)

        with preset(module, name):
            graph = bench.capture(run)
        graphs[label] = (graph,)
        errors[label] = []
        relative[label] = []
        for index, state in enumerate(states):
            ids.copy_(state)
            out.fill_(float("nan"))
            for buf in buffers:
                buf.fill_(float("nan"))
            graph.replay()
            if index == len(references):
                assert torch.isfinite(out).all()
                references.append(out.clone())
            ref = references[index]
            delta = out.float() - ref.float()
            diff = float(delta.abs().max())
            if stress and index == 0:
                assert not torch.count_nonzero(out)
            if stress:
                rel = float(delta.norm() / ref.float().norm().clamp_min(1e-12))
                assert rel < 0.001, (model, m, label, index, rel)
                relative[label].append(rel)
            if diff != 0:
                torch.testing.assert_close(out, ref, rtol=0.018, atol=0.008)
            errors[label].append(diff)
        views = plan.views(*buffers)
        if "total" in views:
            totals[label] = views["total"].tolist()
            assert totals[label][1] == m * k
    samples = bench.measure(graphs, rounds)
    times = {key: [v / len(banks) for v in values] for key, values in samples.items()}
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "shape": [h, i, e, k],
        "counts": counts,
        "copies": len(banks),
        "schedules": {k: p.schedule.name for k, p in plans.items()},
        "layouts": {k: layout(variants[k][0], p, shape) for k, p in plans.items()},
        "max_abs": errors,
        "relative_l2": relative,
        "totals": totals,
        "us": times,
    }


def show(row):
    t = {k: median(v) for k, v in row["us"].items()}
    first = next(iter(t))
    best = min(t, key=t.get)
    print(
        row["model"],
        row["m"],
        first,
        best,
        round(100 * (1 - t[best] / t[first]), 2),
        " ".join(f"{k}:{v:.1f}" for k, v in t.items()),
        flush=True,
    )


def run_file(path, meta, cases, execute):
    done = set()
    if path.exists():
        header, *rows = map(json.loads, path.read_text().splitlines())
        assert header == meta
        done = {r["case"] for r in rows}
    else:
        path.write_text(json.dumps(meta) + "\n")
    for key, args in cases.items():
        if key in done:
            continue
        row = execute(*args)
        row["case"] = key
        with path.open("a") as f:
            print(json.dumps(row), file=f)
        show(row)


def main():
    from reference import baseline

    launch = baseline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    meta, *rows = map(json.loads, (HERE / "samples.jsonl").read_text().splitlines())
    assert meta == dict(bench.metadata(), files=backend(launch))

    def run(row):
        m = row["m"]
        old = row["schedule"]
        variants = {old: (launch, None)}
        for name in candidates(m):
            variants.setdefault(name, (launch, name))
        result = compare(row["model"], m, variants, args.rounds)
        assert result["schedules"][old] == old
        for key in ("seed", "shape", "counts", "copies"):
            assert result[key] == row[key]
        return result

    cases = {f"{c['model']}-{c['m']}": (c,) for c in rows}
    run_file(args.output, dict(meta, rounds=args.rounds), cases, run)


if __name__ == "__main__":
    main()
