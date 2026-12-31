"""Audit selected-region ROCm traces against actual graph IDs, then summarize serving."""

import argparse, csv, json, re, mmap, sys, statistics, itertools, shlex
from collections import Counter, defaultdict
from pathlib import Path

lab = Path(__file__).resolve().parent
runs = lab / "runs"
med = statistics.median
family = re.compile(
    r"^_(projection|bf16_dot|group_dot|split_dot|packed|resident|local_k|stripe|mixed_dot|reduce_k|gdn_pair|stage_a|iterate|row_dot|wmma_vector_store|quadrant|wave_k|hc_down_strip|hc_gated_wmma|hc_up_mix_dot|hc_split_wmma|hc_up_subwave|shared_swiglu|shared_down)(?:_|$)"
)


def hc_counts(row, state, m):
    import ast

    steps = int(row["steps"])
    graph = ast.literal_eval(str(row["graph_families"]))
    eager = ast.literal_eval(str(row["outside_families"]))
    symbols = ("hc_gated_wmma", "hc_up_mix_dot", "hc_split_wmma", "hc_up_subwave")
    inside = sum(graph.get(s, 0) for s in symbols)
    outside = sum(eager.get(s, 0) for s in symbols)
    assert not (inside % steps or outside % steps)
    plan = state.get("hc_up_mix", {})
    captured = {tuple(v) for v in plan.get("captured", ())}
    expected = sum(
        count
        for pitch, count in ((272, 80), (256, 1))
        if (m, 8192, 256, pitch) in captured
    )
    if not int(row["graph_calls"]):
        expected = 0
    assert inside == expected * steps, (row["tag"], "HC", m, inside, expected, steps)
    return inside // steps, outside // steps


def shared_counts(row, state, m):
    """A Qwen4 decode has 40 shared experts with a separate routed path."""
    import ast

    graph = ast.literal_eval(str(row["graph_families"]))
    eager = ast.literal_eval(str(row["outside_families"]))
    plan = state.get("shared_mlp", {})
    stages = {tuple(key): (up, down) for key, up, down in plan.get("stages", ())}
    captured = {tuple(key) for key in plan.get("captured", ())}
    assert captured <= set(stages)
    key = (m, 1024, 2048, 2112)
    selected = (
        stages[key] if int(row["graph_calls"]) and key in captured else (False, False)
    )
    results = {}
    for name, enabled in zip(("shared_swiglu", "shared_down"), selected, strict=True):
        assert eager.get(name, 0) == 0, (row["tag"], name)
        wanted = 40 if enabled else 0
        assert graph.get(name, 0) == wanted * int(row["steps"]), (
            row["tag"],
            m,
            name,
            graph,
            wanted,
        )
        results[name] = wanted
    return results


def dump(p, out):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def events(p, name):
    with (p / f"model_{name}.csv").open() as f:
        yield from csv.DictReader(f)


def graph_keys(p):
    with (p / "model_results.json").open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            first = mm.rfind(b'"kernel_dispatch":[')
            assert first >= 0
            return {
                int(d): int(g)
                for d, g in re.compile(
                    rb'"dispatch_id":(\d+).{0,360}?"graph_exec_id":(\d+)'
                ).findall(mm, first)
            }


def trace(p, *, measured_steps=None, empty_tags=()):
    ids = graph_keys(p)
    regions = {
        r["Function"]: (int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
        for r in events(p, "marker_api_trace")
        if r["Domain"] == "MARKER_CORE_RANGE_API"
    }
    assert regions

    def classify(ts):
        return next((tag for tag, (lo, hi) in regions.items() if lo <= ts < hi), None)

    counts = Counter()
    for r in events(p, "hip_api_trace"):
        if r["Function"] == "hipGraphLaunch":
            tag = classify(int(r["Start_Timestamp"]))
            if tag:
                counts[tag] += 1
    groups = defaultdict(list)
    for r in events(p, "kernel_trace"):
        t = int(r["Start_Timestamp"])
        tag = classify(t)
        if not tag:
            continue
        delta = (int(r["End_Timestamp"]) - t) / 1000
        idx = int(r["Dispatch_Id"])
        in_graph = ids[idx] != 0
        name = r["Kernel_Name"]
        m = family.match(name)
        label = m[1] if m else ""
        groups[tag].append((idx, in_graph, delta, label, name))
    assert set(groups) == set(regions) - set(empty_tags), (
        set(regions) - set(groups),
        empty_tags,
    )
    assert not any(counts[tag] for tag in empty_tags)
    result = []
    for name, rs in groups.items():
        steps = (
            measured_steps
            if measured_steps is not None
            else (5 if "decode_" in name else 1)
        )
        matched = [r for r in rs if r[3]]
        n = len(matched)
        assert n % steps == 0, (name, n)
        assert len(rs) % steps == 0, (name, len(rs))
        g = [r for r in matched if r[1]]
        out = [r for r in matched if not r[1]]
        assert counts[name] % steps == 0
        q = dict(
            tag=name,
            steps=steps,
            graph_calls=counts[name] // steps,
            all_kernels=len(rs) // steps,
            in_graph=sum(r[1] for r in rs) // steps,
            new_kernels=n // steps,
            new_in_graph=len(g) // steps,
            new_outside=len(out) // steps,
            kernel_sum_us=round(sum(r[2] for r in rs) / steps, 3),
            new_sum_us=round(sum(r[2] for r in matched) / steps, 3),
            graph_families=dict(Counter(r[3] for r in g)),
            outside_families=dict(Counter(r[3] for r in out)),
        )
        if measured_steps is not None:
            q["graph_ids"] = sorted({ids[r[0]] for r in rs if r[1]})
        result.append(q)
    return result


def read(p):
    rows = [json.loads(l) for l in (p / "requests.jsonl").read_text().splitlines()]
    assert rows and len(rows) % 7 == 0
    order = [r["round"] for r in rows]
    assert order == [j for j in range(-1, len(rows) // 7 - 1) for _ in range(7)]
    for r in rows:
        assert len(r["ts"]) == r["b"] == len(r["ids"])
        for ts, ids in zip(r["ts"], r["ids"]):
            assert len(ids) == len(ts) == r["length"]
            assert 0 < ts[0] < ts[-1] <= r["seconds"] and ts == sorted(ts)
        assert abs(med(t[0] for t in r["ts"]) * 1e3 - r["ttft"]) < 1e-6
        assert (
            abs(med((t[-3] - t[7]) * 1000 / (len(t) - 10) for t in r["ts"]) - r["ms"])
            < 1e-6
        )
    return [r for r in rows if r["round"] >= 0]


def decode(p):
    def stats(name):
        result = Counter()
        for line in (p / name).read_text().splitlines():
            if (
                line.startswith("vllm:cudagraph_step_tokens_count{")
                and 'batch="decode"' in line
            ):
                result[re.search('runtime_mode="(\\w+)"', line)[1]] = int(
                    float(line.split()[-1])
                )
        return result

    return stats("after.txt") - stats("before.txt")


def requests(paths, debug):
    metrics = []
    digests = set()
    for folder in paths:
        p = runs / folder
        mode = (p / "mode").read_text().strip()
        args = shlex.split((p / "cmd.txt").read_text())
        if mode == "selector":
            i = args.index("--worker-extension-cls")
            assert args[i + 1] == "integration.RDNAWorker"
            logs = (p / "server.log").read_text()
            assert "Leaving foreign" not in logs and "routes disabled" not in logs
            assert "RDNA BF16 gfx1151 vllm," in logs and "pairs disabled" not in logs
            extra = (p / "gdn.patch").read_text() if (p / "gdn.patch").exists() else ""
            if extra:
                assert extra == (lab.parent / "integration/gdn.patch").read_text()
                qsa = (p / "qsa.patch").read_text()
                assert qsa == (lab.parent / "integration/qsa.patch").read_text()
                extra += qsa
                assert (
                    "RDNA BF16 gfx1151 gdn_pair" in logs
                    or "RDNA BF16 gfx1151 qsa_pair" in logs
                )
                assert "/overlay-" in (p / "python_source.txt").read_text()
            if (p / "hc.patch").is_file():
                hc = (p / "hc.patch").read_text()
                assert hc == (lab.parent / "integration/hc.patch").read_text()
                assert "RDNA BF16 gfx1151 HC mix," in logs
                extra += hc
            digests.add(
                (
                    (p / "routes.sha256").read_text(),
                    extra,
                    (p / "worker.sha256").read_text()
                    if (p / "worker.sha256").exists()
                    else "",
                )
            )
            del args[i : i + 2]
        else:
            assert mode == "stock"
        if "--port" in args:
            del args[args.index("--port") + 1]
        assert (p / "kv_dtype").read_text().strip() == "octave_k3v3_compact"
        assert (p / "worktree.patch").read_bytes() == (
            lab.parents[1] / "qwen4-rdna-p0" / "complete.patch"
        ).read_bytes()
        rs = read(p)
        signature = [(r["round"], r["b"], r["n"], r["length"]) for r in rs]
        if metrics:
            assert metrics[0]["signature"] == signature
            assert metrics[0]["args"] == args
        dg = decode(p)
        print(folder, mode, dict(dg))
        assert dg["FULL"] > 0
        metrics.append(
            dict(mode=mode, rs=rs, args=args, signature=signature, graph=dict(dg))
        )
    assert len(metrics) % 2 == 0 and len(digests) == 1
    groups = defaultdict(list)
    orders = defaultdict(lambda: defaultdict(list))
    for idx in range(0, len(metrics), 2):
        control, new = sorted(
            metrics[idx : idx + 2], key=lambda x: x["mode"], reverse=True
        )
        assert control["mode"] == "stock" and new["mode"] == "selector"
        for a, b in zip(control["rs"], new["rs"], strict=True):
            groups[a["n"], a["b"]].append((a, b))
            orders[a["n"], a["b"]][metrics[idx]["mode"]].append((a, b))
    rows = []

    def summarize(values):
        n_tokens = sum(v["b"] * v["length"] for v in values)
        return dict(
            ttft_ms=med(v["ttft"] for v in values),
            tps=1e3 / med(v["ms"] for v in values),
            e2e_tps=n_tokens / sum(v["seconds"] for v in values),
        )

    for (n, b), pairs in sorted(groups.items()):
        g, h = list(zip(*pairs))
        a = summarize(g)
        c = summarize(h)
        exact = 0
        total = 0
        first = 0
        prefix = []
        for x, y in pairs:
            for i, j in zip(x["ids"], y["ids"]):
                total += 1
                exact += int(i == j)
                first += int(i[0] == j[0])
                prefix.append(
                    next((z for z, (k, l) in enumerate(zip(i, j)) if k != l), len(i))
                )
        result = dict(
            tokens=n,
            batch=b,
            pairs=len(pairs),
            length=g[0]["length"],
            stock_ttft=a["ttft_ms"],
            fly_ttft=c["ttft_ms"],
            ttft_saved_pct=100 * (1 - c["ttft_ms"] / a["ttft_ms"]),
            stock_tps=a["tps"],
            fly_tps=c["tps"],
            tps_gain_pct=100 * (c["tps"] / a["tps"] - 1),
            stock_e2e_tps=a["e2e_tps"],
            fly_e2e_tps=c["e2e_tps"],
            e2e_gain_pct=100 * (c["e2e_tps"] / a["e2e_tps"] - 1),
            ttft_wins=sum(x["ttft"] > y["ttft"] for x, y in pairs),
            tps_wins=sum(x["ms"] > y["ms"] for x, y in pairs),
            matches=exact,
            sequences=total,
            first_token_matches=first,
            median_matching_prefix=med(prefix),
        )
        for first_mode, trial in orders[n, b].items():
            control_rows, worker_rows = map(summarize, zip(*trial, strict=True))
            prefix = first_mode + "_first_"
            result[prefix + "ttft_pct"] = 100 * (
                1 - worker_rows["ttft_ms"] / control_rows["ttft_ms"]
            )
            result[prefix + "tps_pct"] = 100 * (
                worker_rows["tps"] / control_rows["tps"] - 1
            )
        result["median_paired_ttft_pct"] = med(
            100 * (1 - y["ttft"] / x["ttft"]) for x, y in pairs
        )
        result["median_paired_tps_pct"] = med(
            100 * (x["ms"] / y["ms"] - 1) for x, y in pairs
        )
        print(
            n,
            b,
            "TTFT / TPS / E2E%",
            *[
                round(result[k], 2)
                for k in ("ttft_saved_pct", "tps_gain_pct", "e2e_gain_pct")
            ],
        )
        rows.append(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in result.items()}
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("trace", "smoke"))
    p.add_argument("tags", nargs="+")
    p.add_argument("-o", "--output", type=Path)
    a = p.parse_args()
    if a.mode == "smoke":
        rows = requests(a.tags, False)
    else:
        rows = []
        for tag in a.tags:
            for r in trace(runs / tag):
                print(
                    tag, r["tag"], r["graph_calls"], r["new_in_graph"], r["new_outside"]
                )
                rows.append(dict(run=tag, **r))
    if a.output:
        dump(a.output, rows)
