"""Reconcile ROCTx regions, HIP graph IDs and actual vLLM decode schedules."""

import argparse
import json
from collections import Counter
from graph_dual_report import study
from model_report import shared_counts, runs, dump, trace, hc_counts


def load(path):
    return json.loads(path.read_bytes())


def inspect(row, m, state, active, *, full=True):
    calls = row["graph_calls"]
    if full:
        assert calls == 1 and len(row["graph_ids"]) == 1, row
    assert (row["in_graph"] > 0) == bool(calls)
    assert not row["outside_families"].get("gdn_pair")
    observed = row["graph_families"].get("gdn_pair", 0)
    controls = state if active else {}
    hc, eager = hc_counts(row, controls, m)
    if full:
        assert eager == 0

    def count(role, width, n):
        keys = controls.get(role + "_pair", {}).get("captured", [])
        return n if calls and any(key[:2] == [m, width] for key in keys) else 0

    gdn = count("gdn", 12288, 30)
    qsa = count("qsa", 9216, 10)
    assert observed == (gdn + qsa) * row["steps"], (row["tag"], gdn, qsa, observed)
    return dict(
        hc_graph=hc,
        hc_eager=eager,
        gdn_graph=gdn,
        qsa_graph=qsa,
        **shared_counts(row, controls, m),
    )


def shrinking(tag, *, selector):
    folder = runs / tag
    data = load(folder / "observed.json")
    assert data["selector"] == selector
    limit = data["limit"]
    assert list(map(len, data["tokens"])) == list(range(1, limit + 1))
    rows = data["steps"]
    assert [r["step"] for r in rows] == list(range(len(rows)))
    empty = [
        r["tag"] for r in rows if not (r["decisions"] or r["samples"] or r["head"])
    ]
    regions = trace(folder, measured_steps=1, empty_tags=empty)
    mixed = data.get("mixed", False)
    total = len(regions)
    assert total == len(rows) - len(empty) and total > 0
    assert mixed or total == limit
    assert all(r["tag"] in empty for r in rows[total:])
    if "positions" in rows[0]:
        assert sorted(p for r in rows for p in r["positions"]) == [
            [i, j] for i in range(limit) for j in range(i + 1)
        ]
    state = {}
    if selector:
        loaded = load(folder / "dispatch_loaded.json")
        state = load(folder / "dispatch_done.json")
        assert loaded.keys() == state.keys() and state["vllm"]["captured"]
        for name, v in state.items():
            assert not (v["missed"] or loaded[name]["missed"])
            assert v["captured"] == loaded[name]["captured"]
    ids = {}
    out = []
    for idx, (observed, region) in enumerate(zip(rows[:total], regions, strict=True)):
        label = observed["tag"]
        assert label == region["tag"]
        (d,) = observed["decisions"]
        m = d["req"]
        assert observed["samples"] == [[m, m, 248320]]
        if not mixed:
            assert m == limit - idx
        positions = observed.get("positions", [])
        if positions:
            assert len(positions) == m
            admitted = sum(t == 0 for _, t in positions)
            assert len({i for i, _ in positions}) == m
        else:
            admitted = m if idx == 0 else 0
        assert d["scheduled"] == (data.get("prompt_tokens", 32) - 1) * admitted + m
        prefill = admitted > 0
        assert mixed or prefill == (idx == 0)
        n = d["rows"]
        assert n >= d["scheduled"]
        calls = region["graph_calls"]
        assert {"FULL": calls == 1, "PIECEWISE": calls > 1, "NONE": calls == 0}[
            d["mode"]
        ]
        if not prefill:
            assert d["mode"] == "FULL"
            ids.setdefault(n, region["graph_ids"])
            assert ids[n] == region["graph_ids"]
        extra = inspect(region, n, state, selector, full=not prefill)
        head = {}
        if selector:
            (head,) = observed["head"]
            assert head["m"] == m and not head["capturing"] and not head["bias"]
            if not prefill:
                assert bool(region["new_outside"]) == head["selected"], (region, head)
        else:
            assert not observed["head"] and not region["new_kernels"]
        out.append(
            dict(
                region=label,
                phase=("prefill" if admitted == m else "mixed")
                if prefill
                else "decode",
                admitted=admitted,
                **d,
                head_m=m,
                head_pitch=head.get("pitch"),
                head_selected=head.get("selected"),
                graph_calls=calls,
                graph_ids=region["graph_ids"],
                kernels=region["all_kernels"],
                custom_inside=region["new_in_graph"],
                custom_outside=region["new_outside"],
                **extra,
            )
        )
    assert len(set(x[0] for x in ids.values())) == len(ids)
    print(
        tag,
        "body row sizes",
        sorted(ids),
        "head row sizes",
        len(out),
        "selected heads",
        sum(bool(r["head_selected"]) for r in out),
    )
    return out, data["tokens"]


def compare(stock, worker):
    base, ref = shrinking(stock, selector=False)
    if not worker:
        return base
    after, attempt = shrinking(worker, selector=True)
    us = load(runs / stock / "observed.json")
    vs = load(runs / worker / "observed.json")
    assert us.get("prompt_tokens", 32) == vs.get("prompt_tokens", 32)
    assert us.get("kv_mib", 7168 if us.get("resident") else 4096) == vs.get(
        "kv_mib", 7168 if vs.get("resident") else 4096
    )
    assert us.get("mixed") == vs.get("mixed") and us.get("resident") == vs.get(
        "resident"
    )
    assert [r.get("positions") for r in us["steps"]] == [
        r.get("positions") for r in vs["steps"]
    ]
    for idx, (a, b) in enumerate(zip(base, after, strict=True)):
        for k in (
            "region",
            "phase",
            "req",
            "scheduled",
            "mode",
            "rows",
            "padded",
            "head_m",
            "graph_calls",
        ):
            assert a[k] == b[k], (k, a, b)
        b["stock_kernels"] = a["kernels"]
        positions = us["steps"][idx].get(
            "positions", [(i, idx) for i in range(idx, len(ref))]
        )
        b["matching_tokens"] = sum(ref[i][t] == attempt[i][t] for i, t in positions)
    print(
        "matching first tokens",
        sum(x[0] == y[0] for x, y in zip(ref, attempt, strict=True)),
        "/",
        len(ref),
    )
    print(
        "identical greedy requests",
        sum(u == v for u, v in zip(ref, attempt, strict=True)),
        "/",
        len(ref),
    )
    return after


def dual(tag):
    folder = runs / tag
    meta = load(folder / "plans.json")
    state = meta["state"]
    assert state["vllm"]["captured"] and not any(k["missed"] for k in state.values())
    groups, diag, (_, _, steps, warm) = study(runs / (tag + ".jsonl"), trial=True)
    assert all(len(v) == 1 for v in groups.values())
    regions = trace(folder, measured_steps=steps - warm)
    seen = {}
    keys = set()
    counts = Counter()
    for row in regions:
        prefix, arm, b = row["tag"].split("_")
        m = int(b)
        assert prefix == "dual" and (m, arm) in diag and (m, arm) not in keys
        keys.add((m, arm))
        incremental = meta.get("incremental", False)
        assert incremental == diag[m, arm].get("incremental", False)
        enabled = dict(state)
        if incremental and arm != "worker":
            enabled.pop("shared_mlp")
            if arm != "independent":
                enabled.pop("hc_up_mix")
        width = meta.get("capture_rows", {}).get(b, m)
        assert m <= width == diag[m, arm].get("capture_rows", m)
        row["batch"], row["capture_rows"] = m, width
        row.update(inspect(row, width, enabled, incremental or arm == "worker"))
        (graph_id,) = row["graph_ids"]
        assert graph_id != 0
        assert graph_id == seen.setdefault((arm, width), graph_id)
        assert len(set(seen.values())) == len(seen)
        if not incremental and arm in ("stock", "repeat"):
            assert not row["new_kernels"]
        heads = meta["observed"][row["tag"]]
        assert len(heads) == steps - warm and all(v == heads[0] for v in heads)
        shape = heads[0]["shape"]
        assert shape[:3] == [m, 248320, 2048]
        selected = (incremental or arm in ("worker", "independent")) and shape in meta[
            "heads"
        ]
        assert selected == heads[0]["selected"]
        row["head_pitch"] = shape[3]
        assert bool(row["new_outside"]) == selected, (row, selected)
        row["head_selected"] = selected
        counts[arm] += row["steps"] * row["new_kernels"]
    assert keys == set(diag)
    print(
        tag,
        len(seen),
        "distinct full graphs",
        steps - warm,
        "replays per arm and live batch",
        dict(counts),
    )
    return regions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("shrink", "dual"))
    p.add_argument("tag")
    p.add_argument("worker", nargs="?")
    args = p.parse_args()
    if args.mode == "dual":
        assert not args.worker
        output = dual(args.tag)
    else:
        output = compare(args.tag, args.worker)
    dump(runs / ((args.worker or args.tag) + "_audit.csv"), output)
