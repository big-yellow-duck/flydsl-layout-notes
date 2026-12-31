"""Generate the short reader-facing report from the full validated exports."""

import csv
from collections import Counter
from pathlib import Path

import measurements
import replay_evidence
import shape_coverage
from hc_gated import evidence as hc_evidence
from lab1151 import graph_dual_report
from shared_mlp import policies as shared_policies

root = Path(__file__).resolve().parent
systems = {"gfx1151": "8060S", "gfx1100": "7900 XTX", "gfx1201": "R9700"}
local = root / "lab1151/runs"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(labels, data):
    data = list(data)
    assert data and all(len(row) == len(labels) for row in data)

    def line(r):
        return "| " + " | ".join(map(str, r)) + " |"

    return "\n".join([line(labels), line(["---"] * len(labels)), *map(line, data)])


def fmt(x, d=2):
    return f"{float(x):,.{d}f}"


def pct(x):
    return f"{float(x):+.1f}%"


def exposure(records, pairs, tp, hc, shared):
    for a, model in systems.items():
        data = [
            r
            for r in records
            if r["arch"] == a and r["source"] in ("vllm", "functional", "mm")
        ]
        assert len({r["id"] for r in data}) == 175
        assert all(r["decision"] in ("stock", "selected") for r in data)

        def count(rows):
            return f"{sum(v['decision'] == 'selected' for v in rows):,} / {len(rows):,}"

        def pair(family, a=a):
            found = [r for r in pairs if r["arch"] == a and r["family"] == family]
            assert len(found) == 2 * len(replay_evidence.MS)
            return f"{sum(r['selected'] for r in found)} / {len(found)}"

        def fused(mode, a=a):
            cases = [r for r in hc if r["arch"] == a and r["mode"] == mode]
            if not cases:
                return "—"
            return f"{sum(r['decision'] == 'fused' for r in cases)} / {len(cases)}"

        other = {
            src: count([r for r in records if r["arch"] == a and r["source"] == src])
            for src in ("logits", "capped")
        }
        active = Counter(r["active_path"] for r in tp if r["arch"] == a)
        assert sum(active.values()) == (0 if a == "gfx1151" else 28)
        yield [
            model,
            count([r for r in data if r["mode"] == "graph"]),
            count([r for r in data if r["mode"] == "eager"]),
            pair("GDN"),
            pair("QSA"),
            fused("graph"),
            fused("eager"),
            count_shared(shared, a),
            other["logits"],
            other["capped"],
            f"{active['pre'] + active['post']} / 28" if active else "—",
        ]


def serve(rows):
    for r in rows:
        yield [
            r["tokens"],
            r["batch"],
            r["pairs"],
            fmt(r["stock_ttft"], 1),
            fmt(r["fly_ttft"], 1),
            pct(r["ttft_saved_pct"]),
            fmt(r["stock_tps"]),
            fmt(r["fly_tps"]),
            pct(r["tps_gain_pct"]),
            f"{r['tps_wins']} / {r['pairs']}",
            f"{r['first_token_matches']} / {r['sequences']}",
        ]


def prefs(rows):
    for r in rows:
        if r["test"] not in ("teacher_aa", "teacher_final", "stock_b8_to_b1") or r[
            "suite"
        ] not in ("ids", "text", "piece"):
            continue
        kind = {
            "teacher_aa": "Repeat stock",
            "teacher_final": "Worker",
            "stock_b8_to_b1": "Stock batch 8 vs 1",
        }[r["test"]]
        yield [
            kind,
            r["suite"],
            f"{r['matches']} / {r['positions']}",
            f"{r['mismatches_high_confidence']} / {r['high_confidence_stock']}",
            fmt(r["mean_tv"], 6),
            fmt(r["delta_nll"], 5),
            fmt(r["max_top_regret"], 5),
        ]


def stack(rows):
    for r in rows:
        if int(r["tp"]) != 1 or int(r["m"]) not in (1, 4, 8, 64, 128, 512):
            continue
        yield [
            systems[r["arch"]],
            r["m"],
            *(
                fmt(float(r[x + "_us"]) / 1000, 3)
                for x in ("stock", "independent", "worker")
            ),
            pct(r["stock_saved_pct"]),
            pct(r["independent_saved_pct"]),
            fmt(r["max_aa_drift_pct"]) + "%",
        ]


def hc_layers(rows):
    for r in rows:
        if r["mode"] != "graph" or r["stride"] != 272 or r["m"] not in (1, 8, 128, 512):
            continue
        selected = r["decision"] == "fused"
        assert not selected or r["layers"] == 80
        yield [
            systems[r["arch"]],
            r["m"],
            r["kernel"].upper() if selected else "Prior",
            *(
                fmt(r["rotate_" + t + "_us"]) if selected else "—"
                for t in ("stock", "independent", "trial")
            ),
            pct(r["rotate_independent_saved_pct"]) if selected else "—",
            f"{r['independent_dispatches']} → {r['worker_dispatches']}"
            if selected
            else "—",
        ]


def examples(records):
    # Show matched comparisons, including rows left at stock.
    for arch, name in systems.items():
        for sid, source, m in [
            (4, "vllm", 1),
            (4, "vllm", 8),
            (4, "vllm", 128),
            (128, "capped", 128),
            (143, "capped", 128),
        ]:
            items = [
                r
                for r in records
                if r["arch"] == arch
                and int(r["id"]) == sid
                and r["source"] == source
                and r["mode"] == "eager"
                and int(r["m"]) == m
            ]
            assert items, (arch, sid, source, m)
            for r in sorted(items, key=lambda v: int(v["stride"])):
                op = {4: "Qwen4", 128: "Mini", 143: "Small"}[sid]
                selected = r["decision"] == "selected"
                action = (
                    r["kernel"]
                    if selected
                    else "stock"
                    if r["decision"] == "stock"
                    else "unfused"
                )
                stock = fmt(r["stock_us"]) if r.get("stock_us") else "—"
                yield [
                    name,
                    op,
                    m,
                    r["stride"],
                    action,
                    stock,
                    fmt(r["policy_estimate_us"]) if selected else "—",
                    pct(r["saved_pct"]) if selected else "—",
                    fmt(r["reference_pct"], 1) + "%" if r.get("reference_pct") else "—",
                ]


def count_shared(shared, arch):
    cases = [r for r in shared if r["arch"] == arch]
    keys = {r["key"] for r in cases}
    assert len(keys) == 42
    return f"{len(shared_policies.active(cases))} / {len(keys)}"


def shared_layers(hip, compiled):
    # Show both activation semantics. Use the complete experiment data for
    # each mode instead of mixing the controls and times across runs.
    by_key = {r["key"]: r for r in hip if r["policy"] == "auto"}
    assert shared_policies.active(hip) == shared_policies.active(compiled)
    for r in compiled:
        if int(r["m"]) not in (1, 4, 8, 64, 512, 2048) or r["policy"] != "auto":
            continue
        k = r["key"]
        base = by_key[k]
        assert (
            r["kernel_family"] == base["kernel_family"]
            and r["status"] == base["status"] == "selected"
        )
        yield [
            systems[r["arch"]],
            r["tp"],
            r["m"],
            r["kernel_family"],
            *(
                fmt(r["rotate_" + col + "_us"])
                for col in ("stock", "independent", "trial")
            ),
            pct(r["rotate_stock_saved_pct"]),
            pct(base["rotate_stock_saved_pct"]),
            f"{r['stock_dispatches']} → {r['worker_dispatches']}",
        ]


def dual(path, incremental):
    rows = read(path)
    names = rows[0]["evidence"].split("|")
    assert all(Path(n).name == n for n in names)
    rebuilt = graph_dual_report.summarize([local / n for n in names])
    assert rows == [{k: str(x) for k, x in r.items()} for r in rebuilt]
    assert {r["batch"] for r in rebuilt} == {1, 4, 5, 8}
    assert all(
        (r["policies"] == "pairs,pairs,hc,shared") == incremental for r in rebuilt
    )
    for r in rebuilt:
        if r["metric"] != "graph_ms":
            continue
        arms = (
            ("pairs", "repeat", "plus_hc", "plus_shared")
            if incremental
            else ("stock", "repeat", "independent", "worker")
        )

        def saving(base, arms=arms, r=r):
            k = arms[3] + "_vs_" + arms[base]
            return pct(r[k + "_pct"]) + ("" if r[k + "_passes"] else "*")

        yield [
            r["batch"],
            r["capture_rows"],
            *(fmt(r[k], 3) for k in arms),
            saving(0),
            saving(2),
            fmt(r["drift_pct"]) + "%",
        ]


def generate():
    rows = measurements.export(None, [a[3:] for a in systems], strict=True)
    coverage = shape_coverage.collect(rows, strict=True)
    tp = shape_coverage.tp_results(root, rows, strict=True)
    pairs = shape_coverage.pair_results(root)
    hc = hc_evidence.load()
    data = shared_policies.load()
    shared, compiled = data["hip"], data["compiled"]
    replays = replay_evidence.load(root, pairs, True)
    quality = replay_evidence.quality(local / "teacher_results.csv", True)
    requests = read(local / "serving.csv")
    assert len(requests) == 7 and all(int(r["pairs"]) >= 4 for r in requests)
    blocks = [
        "# RDNA BF16 inference results",
        "[Worker guide](integration/README.md) · [Test methods](TUNING.md) · [Shape tracker](RDNA-BF16-tracker.xlsx) · [Every decision](coverage.csv) · [Selected configurations](routes.csv)",
        "## Qwen4 serving on the Radeon 8060S",
        "The [streaming smoke test](lab1151/runs/serving.csv) compares the same Qwen4-35B-A3B-NVFP4 snapshot, Octave compact K3V3 KV cache, P0 changes, FlyDSL experts and graph policy. Only the candidate enables the BF16 worker with paired GDN and QSA projections, fused hyper-connections and shared experts. Stock ran first and last. Each server launch used warmups and two measured rounds. Positive values mean time saved or throughput gained. This short test covers loopback requests on a single machine.",
        table(
            [
                "Prompt tokens",
                "Batch",
                "Pairs",
                "Stock TTFT ms",
                "Worker TTFT ms",
                "TTFT saved",
                "Stock tok/s",
                "Worker tok/s",
                "Decode gain",
                "Decode wins",
                "First token matches",
            ],
            serve(requests),
        ),
        "TTFT measures the arrival of the first token. Decode tok/s is the reciprocal of the median per-sequence inter-token interval, excluding the first token. The CSV also reports aggregate throughput including prefill, paired differences, launch-order effects and exact sequence matches. Small or order-dependent differences are inconclusive.",
        "## Within-engine FULL replay on the 8060S",
        "Each [four-way replay](lab1151/runs/graph_dual.csv) uses the same engine, model, prompt and forced token history. We capture the same graph size separately for two copies of the control, the intermediate configuration and the final worker. The tables show mean run medians in milliseconds per model graph, excluding eager logits and sampling. The original operations run inside the same worker and custom operator boundaries for both controls. The HTTP measurements above use separate processes.",
        table(
            [
                "Batch",
                "Captured rows",
                "Stock",
                "Repeat",
                "Singles",
                "Worker",
                "vs stock",
                "vs singles",
                "Control drift",
            ],
            dual(local / "graph_dual.csv", False),
        ),
        "The [incremental comparison](lab1151/runs/incremental.csv) holds the selected single and paired projections constant. The third capture adds fused HC. The last adds the shared expert.",
        table(
            [
                "Batch",
                "Captured rows",
                "Pairs",
                "Repeat",
                "+ HC",
                "+ shared",
                "vs pairs",
                "vs HC",
                "Control drift",
            ],
            dual(local / "incremental.csv", True),
        ),
        "Each of two runs uses all 24 execution orders. Savings show the smaller paired median across both runs and both copies of the control where available. The asterisk marks an inconclusive result. A pass requires 18 wins in 24 rounds, positive gains in both relative orders and a gain of at least 1% and twice the stock repeat drift in each run.",
        "## Fixed-prefix checks",
        "The [logit comparison](lab1151/runs/teacher_results.csv) forces identical histories and verifies each sampled position. Text uses held-out continuations from pinned vLLM documentation and source. The short piecewise test starts with 16 tokens. The synthetic ID suite follows stock predictions. Its likelihood is not a language benchmark. Confidence here means a stock top-token probability of at least 90%. TV is total variation distance. Positive ΔNLL means the next target token was less likely on average.",
        table(
            [
                "Test",
                "Suite",
                "Same top token",
                "Confident changes",
                "Mean TV",
                "ΔNLL",
                "Max top logit loss",
            ],
            prefs(quality),
        ),
        "## Matched BF16 projections",
        "Each [120-operation graph](projection_replays.csv) contains the two inputs and output projection of 30 GDN and 10 QSA layers at TP1. The 8060S uses the local checkpoint and captured activations. The discrete cards use generated inputs and weights for this comparison. Independent uses the selected single projections. Worker also uses approved pairs. Attention, expert kernels, sampling, TP communication and the LM head are outside these times. The last column shows the largest difference between duplicate stock controls.",
        table(
            [
                "GPU",
                "M",
                "Stock ms",
                "Independent ms",
                "Worker ms",
                "vs stock",
                "vs independent",
                "Stock drift",
            ],
            stack(replays),
        ),
        "## Hyper-connections",
        "The [HC experiment](hc_gated/results.csv) compares the entire SiLU, 8,192 × 256 projection and four-way gated mean. Each selected graph case below uses 80 distinct weights and a 272-element activation pitch. The R9700 uses checkpoint weights with generated activations, the 7900 XTX uses generated operands, and the 8060S tests captured and generated activations. Times are per layer. Prior includes the independent selector and the existing P0 path. A dash means the prior path was retained. Dispatch counts come from separate profiler runs.",
        table(
            [
                "GPU",
                "M",
                "Worker",
                "Stock µs",
                "Prior µs",
                "Worker µs",
                "vs prior",
                "Launches",
            ],
            hc_layers(hc),
        ),
        "## Shared expert",
        "These rows show the default shared-expert selections within a 40-layer rotation. Ordered kernels preserve the vLLM wave reduction and SiLU rounding at small M. The throughput setting can instead select another qualified dot kernel. WMMA covers larger batches. Stock, independent projections and the two-stage worker use the [compiled native activation](shared_mlp/compiled_results.csv). The [HIP comparison](shared_mlp/results.csv) was timed separately because it rounds SiLU earlier. The last column comes from profiler traces. TP2 covers one shard at a time, including on the single 8060S. The measurement excludes the routed experts, communication and their overlap with this work.",
        table(
            [
                "GPU",
                "TP",
                "M",
                "Kernel",
                "Stock µs",
                "Independent µs",
                "Worker µs",
                "Compiled saved",
                "HIP saved",
                "Launches",
            ],
            shared_layers(shared, compiled),
        ),
        "## LM heads",
        "These [individual eager calls](coverage.csv) use rank-local weights at TP1. Qwen4 returns BF16 and the test includes conversion to FP32. Mini and Small compare the fused FP32 projection and soft cap with the complete stock computation on generated weights. A dash means no selected fused or BF16 replacement is being timed in that cell. Pitches are in BF16 elements. The cold reference uses the slower of reading both inputs once and computing at the measured WMMA rate. It excludes stores and host overhead. It estimates the cost of one cold call. Cache reuse can raise the measured percentage above 100%.",
        table(
            [
                "GPU",
                "Head",
                "M",
                "Pitch",
                "Decision",
                "Stock µs",
                "Worker µs",
                "Saved",
                "Reference reached",
            ],
            examples(coverage),
        ),
        "## What the worker selects",
        "Each entry is a selected count divided by the reviewed count. The BF16 columns include all 175 BF16 geometries across callers, pitches, modes and row counts. A single shape can contribute several measurements. GDN and QSA use extra two-output graph calls. HC counts both activation pitches. Shared expert counts both local widths once per M. FP32 and cap columns count rank-local cases. TP2 counts an approved complete logits path with a collective on both ranks. Outside approved keys the worker keeps the existing operation.",
        table(
            [
                "GPU",
                "BF16 graph",
                "BF16 eager",
                "GDN pairs",
                "QSA pairs",
                "HC graph",
                "HC eager",
                "Shared expert",
                "FP32 head",
                "Fused cap",
                "TP2 logits",
            ],
            exposure(coverage, pairs, tp, hc, shared),
        ),
        "The [8060S](lab1151/README.md), [7900 XTX](lab1100/README.md) and [R9700](lab1201/README.md) labs retain shape-specific timings and profiler details. The [calibration table](ceilings.csv) lists each device separately. Architecture-specific results apply to these cards, drivers and model layouts.",
    ]
    return "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    report = generate()
    (root / "BENCHMARKS.md").write_text(report)
