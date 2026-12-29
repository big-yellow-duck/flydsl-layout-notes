"""Validate and summarize the vLLM runs independently of the serving environment."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from fetch import HERE, MODELS
from vllm_batches import BATCHES, GENERATE, PROMPT
from vllm_shapes import FLY, TORCH, expected_shapes
from workload import CASES, MS, PEAK_BW, PEAK_TF, RESULTS, digest, roof, rows_for

ARCHIVE = RESULTS / "vllm.json.gz"


def layer_results(data):
    assert data["harness"] == digest(HERE / "vllm_bench.py")
    assert data["timing"] == digest(HERE / "bench.py")
    assert data["calibration"] == digest(RESULTS / "calibration.json")
    assert data["weights"] == digest(HERE / "hashes.json")
    assert data["sources"]["overrides"] == digest(HERE / "vllm_shapes.py")
    assert data["device"]["arch"].split(":")[0] == "gfx1151"
    observed = {(r["key"], r["m"]): r for r in data["rows"]}
    assert len(observed) == len(data["rows"])
    assert set(observed) == {(key, m) for key in CASES for m in rows_for(key)}
    for key, case in CASES.items():
        prep = data["preparation_us"][key]
        assert prep.keys() == {"torch", "flydsl"}
        assert all(
            len(samples) == data["rounds"] and min(samples) > 0
            for samples in prep.values()
        )
        for m in rows_for(key):
            r = observed[key, m]
            n, k = case["n"], case["k"]
            assert (n, k) == (r["n"], r["k"])
            count = 1 if case["scalar"] else n
            ideal = roof(m, n, k, count)
            assert math.isclose(ideal, r["roof_us"])
            assert r["worst_normalized_error"] <= 1
            times = r["samples_us"]
            for name, samples in times.items():
                assert len(samples) == data["rounds"] and min(samples) > 0
                assert r["relative_l2"][name] < 0.01
            old = median(times["torch"])
            new = median(times["flydsl"])
            yield {
                "key": key,
                "m": m,
                "n": n,
                "k": k,
                "torch_us": old,
                "flydsl_us": new,
                "torch_prepare_us": median(prep["torch"]),
                "flydsl_prepare_us": median(prep["flydsl"]),
                "speedup": old / new,
                "flydsl_pct": ideal * 100 / new,
                "flydsl_hardware_pct": 100
                * roof(m, n, k, count, bandwidth=PEAK_BW, compute=PEAK_TF)
                / new,
                "torch_rel_l2": r["relative_l2"]["torch"],
                "flydsl_rel_l2": r["relative_l2"]["flydsl"],
            }


def check_trace(key, run):
    shapes = expected_shapes(key)
    assert run["revision"] == MODELS[key]["rev"]
    assert shapes == run["shapes"]
    kind = TORCH if run["backend"] == "torch" else FLY
    assert run["kernels"][kind] == sum(shapes.values())
    if "throughput" in run:
        tp = run["throughput"]
        trials = len(tp["samples_s"])
        assert trials == len(tp["telemetry"]) and min(tp["samples_s"]) > 0
        assert math.isclose(
            tp["tokens"] / median(tp["samples_s"]), tp["tokens_per_second"]
        )
        assert tp["modes"] and all(m["steps"] > 0 for m in tp["modes"])
        # One 4-request prefill returns the first output token for each prompt.
        # The remaining 31 decoding steps each process one token per request.
        prompts = sum(d["rows"] for d in run["decoded"])
        assert len(run["decoded"]) == 4 and tp["tokens"] == 128
        assert sum(m["steps"] for m in tp["modes"]) == trials * 32
        assert sum(m["unpadded_tokens"] for m in tp["modes"]) == trials * (
            prompts + 31 * 4
        )
    if run["compiled"]:
        return
    assert set(run["trace"]) == set(shapes)
    assert len({tuple(t) for t in run["trace"].values()}) == 1
    if "prefill" in run:
        observed = [x["m"] for x in run["prefill"]]
        assert run["prefill_trace"] == dict.fromkeys(shapes, observed)
    if "sustained" not in run:
        return
    expected = Counter()
    ideal = 0
    for c in MODELS[key]["cases"].values():
        n, k = c["n"], c["k"]
        for m in run["trace"][f"{n}x{k}"]:
            expected[m, n, k] += c["layers"]
            ideal += c["layers"] * roof(m, n, k, 1 if c["scalar"] else n)
    assert run["sustained"]["base"]["shapes"] == run["sustained"]["torch"]["shapes"]
    for control, replay in run["sustained"].items():
        assert expected == Counter(map(tuple, replay["shapes"]))
        assert math.isclose(ideal / 1000, replay["roof_ms"])
        for tag in (control, "tuned"):
            samples = replay["samples_ms"][tag]
            assert len(samples) == len(replay["telemetry"]) and min(samples) > 0
            assert replay["median_ms"][tag] == median(samples)
            error = replay["errors"][tag]
            assert error["relative_l2"] < 0.01
            if tag != "torch":
                assert (error["max_normalized"] > 1) == bool(error["flagged"])
                assert error["flagged"] == error["matched"]
                assert error["checked"] == sum(m * n for m, n, _ in replay["shapes"])


def compare(a, b):
    """Count greedy matches and logprob drift while the histories still agree."""
    match = 0
    n = 0
    differences = []
    for x, y in zip(a["decoded"], b["decoded"], strict=True):
        assert x["prompt"] == y["prompt"] and x["rows"] == y["rows"]
        n += max(len(x["ids"]), len(y["ids"]))
        for idx, (left, right) in enumerate(zip(x["ids"], y["ids"])):
            if left != right:
                break
            match += 1
            differences.append(
                abs(x["logprobs"][idx][str(left)] - y["logprobs"][idx][str(right)])
            )
    return f"{match}/{n}", max(differences, default=0)


def loads(data):
    checks = defaultdict(dict)
    index = {model["model"]: key for key, model in MODELS.items()}
    layers = data["layers"]
    assert layers["selector"] == digest(HERE.parent / "adaptive/gfx1151.py")
    assert layers["kernel"] == digest(HERE.parent / "adaptive/adaptive.py")
    for run in data["evals"]:
        assert run["harness"] == digest(HERE / "vllm_eval.py")
        assert run["sources"] == layers["sources"]
    for run in data["runs"]:
        assert run["sources"] == layers["sources"]
        assert run["harness"] == digest(HERE / "vllm_smoke.py")
        assert run["device"] == layers["device"]["arch"]
        assert run["torch"] == layers["device"]["torch"]
        assert run["vllm"] == layers["vllm"]
        if "sustained" in run:
            for name, signature in run["replay_sources"].items():
                assert signature == digest(HERE / name)
        key = index[run["model"]]
        check_trace(key, run)
        name = run["backend"] if not run["compiled"] else run["backend"] + "-compiled"
        assert name not in checks[key]
        checks[key][name] = run
        if run["backend"] == "flydsl":
            for tag in ("selector", "kernel"):
                assert run[tag] == data["layers"][tag]
    assert checks.keys() == MODELS.keys()
    for runs in checks.values():
        assert runs.keys() == {"torch", "flydsl", "torch-compiled", "flydsl-compiled"}
        assert {r["max_batched_tokens"] for r in runs.values()} == {2048}
    return checks


def modes(run):
    return ", ".join(
        f"{r['batch']} {r['mode'].split('.')[-1]} × {r['steps']}"
        for r in sorted(
            run["throughput"]["modes"], key=lambda r: (r["batch"], r["mode"])
        )
    )


def spread(run):
    tp = run["throughput"]
    rates = [tp["tokens"] / t for t in tp["samples_s"]]
    temp = [r["temp1_input"] / 1000 for r in tp["telemetry"] if "temp1_input" in r]
    clocks = [r["freq1_input"] / 1e6 for r in tp["telemetry"] if "freq1_input" in r]
    peak = f"{max(temp):.0f}" if temp else "—"
    clock = f"{median(clocks):.0f}" if clocks else "—"
    return f"{min(rates):.2f}–{max(rates):.2f} | {peak} | {clock}"


def batch_report(data):
    layers = data["layers"]
    runs = {}
    for run in data["batches"]:
        key = run["model"]
        assert run["revision"] == MODELS[key]["rev"]
        assert run["harness"] == digest(HERE / "vllm_batches.py")
        assert run["timing"] == digest(HERE / "bench.py")
        assert run["driver"] == digest(HERE / "vllm_smoke.py")
        assert run["sources"] == layers["sources"] and run["vllm"] == layers["vllm"]
        assert run["device"] == layers["device"]["arch"]
        assert run["torch"] == layers["device"]["torch"]
        assert run["shapes"] == expected_shapes(key)
        expected = TORCH if run["backend"] == "torch" else FLY
        assert run["kernels"][expected] == sum(run["shapes"].values())
        if expected == FLY:
            for tag in ("selector", "kernel"):
                assert run[tag] == layers[tag]
        counts = Counter(r["batch"] for r in run["rows"])
        assert counts == dict.fromkeys(BATCHES, run["rounds"])
        assert (key, run["backend"]) not in runs
        runs[key, run["backend"]] = run

    def rates(run, b):
        rows = [r for r in run["rows"] if r["batch"] == b]
        full = 0
        for r in rows:
            assert 0 < r["decode_s"] < r["wall_s"] and r["first_s"] > 0
            phases = Counter()
            for name, (steps, tokens) in r["steps"].items():
                phase, _ = name.split("/")
                assert phase in ("prefill", "decode")
                assert tokens == steps * b * (PROMPT if phase == "prefill" else 1)
                phases[phase] += steps
            assert phases == {"prefill": 1, "decode": GENERATE - 1}
            full += r["steps"].get("decode/FULL", [0])[0]
        span = median(r["decode_s"] for r in rows)
        first = median(r["first_s"] for r in rows) * 1000
        rate = b * (GENERATE - 1) / span
        wall = b * GENERATE / median(r["wall_s"] for r in rows)
        return first, rate, wall, f"{full}/{len(rows) * (GENERATE - 1)}"

    (rounds,) = {run["rounds"] for run in runs.values()}
    temps = [
        r["telemetry"]["temp1_input"] / 1000
        for run in runs.values()
        for r in run["rows"]
        if "temp1_input" in r["telemetry"]
    ]
    lines = [
        "",
        "## Qwen batch sweep",
        "",
        f"Each request has {PROMPT} pre-tokenized input and {GENERATE} output tokens. All B requests start and finish together. The prefill has M={PROMPT}×B rows, then {GENERATE - 1} decode steps use M=B. The engine records first-token latency and the time from the first to the last token. Decode throughput divides the remaining tokens across all requests by that interval. Total throughput uses all output tokens and wall time, including prefill. Each column reports a median across {rounds} shuffled rounds after a warmup at every size.",
        "",
        "The two numbers in each cell are Torch / FlyDSL. The last column counts full-graph decode steps on each backend. The model uses a separate 26 GiB KV cache budget for this sweep.",
        "",
        "| Model | B | First token ms | Decode tok/s | Decode speedup | Total tok/s | Full steps |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("qad", "q38"):
        a, b = runs[key, "torch"], runs[key, "flydsl"]
        assert a["prompts"] == b["prompts"] and a["settings"] == b["settings"]
        assert [r["batch"] for r in a["rows"]] == [r["batch"] for r in b["rows"]]
        for size in BATCHES:
            ta, da, wa, ca = rates(a, size)
            tb, db, wb, cb = rates(b, size)
            lines.append(
                f"| {key} | {size} | {ta:.1f} / {tb:.1f} | {da:.2f} / {db:.2f} | {db / da:.3f}× | {wa:.2f} / {wb:.2f} | {ca} / {cb} |"
            )
    if temps:
        lines.extend(
            [
                "",
                f"GPU temperatures after a batch ranged from {min(temps):.0f} to {max(temps):.0f} °C. Long batches can run at reduced clocks. Cooldowns between batches are outside the timers.",
            ]
        )
    return lines


def report(data, rows):
    checks = loads(data)
    lines = [
        "# TP=1 vLLM measurements on gfx1151",
        "",
        "[Reproduction and model settings](../README.md) · [Layer timings](vllm.csv) · [Raw samples, tokens, logprobs and traces](vllm.json.gz)",
        "",
        "## Full generation",
        "",
        "Four prompts run together, with prefix caching disabled. The timed eager runs each generate 128 tokens, including prefill time. Each backend runs in its own process with one warmup. The speedup compares median wall times. Weight storage counts the W8A16 matrices alone.",
        "",
        "| Checkpoint | Linears | Torch GiB | FlyDSL GiB | Runs per backend | Torch tok/s | FlyDSL tok/s | Speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, runs in checks.items():
        a, b = runs["torch"], runs["flydsl"]
        assert a["trace"] == b["trace"] and a["weight_bytes"] == 2 * b["weight_bytes"]
        old, new = a["throughput"], b["throughput"]
        trials = len(old["samples_s"])
        assert trials == len(new["samples_s"]) and old["tokens"] == new["tokens"] == 128
        x, y = old["tokens_per_second"], new["tokens_per_second"]
        lines.append(
            f"| {key} | {sum(a['shapes'].values())} | {a['weight_bytes'] / 2**30:.2f} | {b['weight_bytes'] / 2**30:.2f} | {trials} | {x:.2f} | {y:.2f} | {y / x:.3f}× |"
        )
    lines.extend(
        [
            "",
            "## Compiled generation and graph coverage",
            "",
            "The compiled runs use the same four prompts, number of repetitions, 2,048-token scheduler budget and KV cache size. Prometheus step histograms count actual forwards during the timed calls, including any eager steps. The graph modes below use vLLM's names on ROCm. No graph capture or compilation time is included.",
            "",
            "| Checkpoint | Torch tok/s | FlyDSL tok/s | Speedup | Torch steps | FlyDSL steps | Matched greedy prefix |",
            "| --- | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for key, runs in checks.items():
        old, new = runs["torch-compiled"], runs["flydsl-compiled"]
        x, y = (r["throughput"]["tokens_per_second"] for r in (old, new))
        assert all(r["throughput"]["tokens"] == 128 for r in runs.values())
        assert len({len(r["throughput"]["samples_s"]) for r in runs.values()}) == 1
        matched, _ = compare(old, new)
        lines.append(
            f"| {key} | {x:.2f} | {y:.2f} | {y / x:.3f}× | {modes(old)} | {modes(new)} | {matched} |"
        )
    lines.extend(
        [
            "",
            "### Variation across repetitions",
            "",
            "The ranges show the slowest and fastest of the timed runs. A sensor reading follows each repetition. The temperature and GPU clock columns summarize those snapshots. They can miss changes within a run. A cooldown before a run is excluded from its wall time.",
            "",
            "| Checkpoint | Mode | Torch tok/s | Max °C | Median MHz | FlyDSL tok/s | Max °C | Median MHz |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, runs in checks.items():
        for label, suffix in (("Eager", ""), ("Compiled", "-compiled")):
            old, new = runs["torch" + suffix], runs["flydsl" + suffix]
            lines.append(f"| {key} | {label} | {spread(old)} | {spread(new)} |")
    if data.get("batches"):
        lines.extend(batch_report(data))
    lines.extend(
        [
            "",
            "## Generation checks",
            "",
            "For the four short greedy prompts, token matches count the common prefix of each response. The logprob difference uses those matched tokens only. The last column compares the first generated token for each additional prefill length, using the same input tokens on both backends.",
            "",
            "| Checkpoint | FlyDSL mode vs eager Torch | Greedy prefix | Max absolute logprob difference | Matched prefill outputs |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    lengths = {}
    for key, runs in checks.items():
        a = runs["torch"]
        for name in ("flydsl", "flydsl-compiled"):
            if name not in runs:
                continue
            b = runs[name]
            matched, delta = compare(a, b)
            prefills = "—"
            if "prefill" in b:
                lengths[key] = [r["m"] for r in b["prefill"]]
                assert lengths[key] == [r["m"] for r in a["prefill"]]
                pairs = zip(a["prefill"], b["prefill"], strict=True)
                count = sum(u["token"] == v["token"] for u, v in pairs)
                prefills = f"{count}/{len(lengths[key])}"
            mode = "compiled" if b["compiled"] else "eager"
            lines.append(f"| {key} | {mode} | {matched} | {delta:.5f} | {prefills} |")
    for ms in dict.fromkeys(map(tuple, lengths.values())):
        models = ", ".join(key for key, sizes in lengths.items() if tuple(sizes) == ms)
        lines.extend(
            [
                "",
                f"Verified prefill row counts for {models} were {', '.join(map(str, ms))}.",
            ]
        )
    for key, runs in checks.items():
        old, new = runs["torch"], runs["flydsl"]
        if "chat" not in new:
            continue
        assert old["chat_stops"] == new["chat_stops"]
        pairs = list(zip(old["chat"], new["chat"], strict=True))
        assert all(x["input_ids"] == y["input_ids"] for x, y in pairs)
        exact = sum(x["ids"] == y["ids"] for x, y in pairs)
        lines.extend(
            [
                "",
                f"### Chat check for {key}",
                "",
                f"The checkpoint's chat template and stop tokens {new['chat_stops']} produced {exact}/{len(pairs)} identical greedy responses. This is a smoke test, with a limit of 20 output tokens.",
                "",
                "| Question | Torch | FlyDSL |",
                "| --- | --- | --- |",
            ]
        )
        for x, y in pairs:
            text = [
                r["output"].replace("|", "&#124;").replace("\n", "<br>") for r in (x, y)
            ]
            lines.append(f"| {x['question']} | {text[0]} | {text[1]} |")
    if data.get("evals"):
        lines.extend(
            [
                "",
                "## Five-shot GSM8K check",
                "",
                "vLLM's offline evaluator uses the first test examples, greedy completion and a 256-token output limit. The two backends use the same prompts and checkpoint settings. This subset can catch large integration errors. It is too small to establish model quality or statistical equivalence.",
                "",
                "| Checkpoint | Questions | Torch correct | FlyDSL correct | Torch invalid | FlyDSL invalid | FlyDSL steps | Most frequent M (steps) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        tests = {(r["model"], r["backend"]): r for r in data["evals"]}
        for key in ("qad", "q38"):
            cfg = MODELS[key]
            t, f = (tests[cfg["model"], backend] for backend in ("torch", "flydsl"))
            assert t["revision"] == f["revision"] == cfg["rev"]
            assert t["shapes"] == f["shapes"] == expected_shapes(key)
            assert f["selector"] == data["layers"]["selector"]
            assert f["kernel"] == data["layers"]["kernel"]
            a, b = t["metrics"], f["metrics"]
            n = a["num_questions"]
            assert n == b["num_questions"]
            assert a["num_shots"] == b["num_shots"] == 5
            assert a["max_tokens"] == b["max_tokens"] == 256
            rows_by_m = f["row_counts"]
            top = sorted(rows_by_m.items(), key=lambda pair: (-pair[1], int(pair[0])))[
                :5
            ]
            labels = ", ".join(f"{m} ({freq})" for m, freq in top)
            lines.append(
                f"| {key} | {n} | {round(n * a['accuracy'])} | {round(n * b['accuracy'])} | {round(n * a['invalid_rate'])} | {round(n * b['invalid_rate'])} | {sum(rows_by_m.values())} | {labels} |"
            )
    lines.extend(
        [
            "",
            "## Replay of observed W8A16 calls",
            "",
            "The eager FlyDSL run captures the actual inputs and loaded weights for every W8A16 projection in the short prompts. Each backend replays the same sequence as a HIP graph. These times exclude attention, other layers and scheduling. The roofline time sums the individual W8A16 lower bounds. To bound memory use, the original selector and the Torch fallback are timed in separate pairs with the tuned kernel. Each pair alternates order. Torch expands the weights to BF16 once on load. Its comparison reports speedup against the tuned timings from that pair.",
            "",
            "| Checkpoint | Observed M × steps | Calls | Pairs | Ideal ms | Original ms | Tuned ms | Original % | Tuned % | Torch ms | Tuned ms with Torch | Tuned vs Torch |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, runs in checks.items():
        b = runs["flydsl"]
        if "sustained" not in b:
            continue
        totals = Counter(next(iter(b["trace"].values())))
        counts = ", ".join(f"{m} × {c}" for m, c in totals.items())
        r, tr = (b["sustained"][tag] for tag in ("base", "torch"))
        ideal = r["roof_ms"]
        n, nt = (len(part["samples_ms"]["tuned"]) for part in (r, tr))
        a, f = (r["median_ms"][name] for name in ("base", "tuned"))
        t, ft = (tr["median_ms"][name] for name in ("torch", "tuned"))
        lines.append(
            f"| {key} | {counts} | {len(r['shapes'])} | {n} + {nt} | {ideal:.2f} | {a:.2f} | {f:.2f} | {100 * ideal / a:.1f}% | {100 * ideal / f:.1f}% | {t:.2f} | {ft:.2f} | {t / ft:.3f}× |"
        )
    lines.extend(
        [
            "",
            "### Replay error checks",
            "",
            "These inputs are the actual model activations. For both FP8 kernels the first test compares all elements to FP32 using the same tolerance as in the isolated benchmark. Every element outside tolerance is recomputed in FP64, then with [independent Triton kernels](../verify_reductions.py) on decoded BF16 operands in the same reduction order. The last column gives the largest absolute difference from FP64 divided by the sum of the absolute scaled products for the flagged elements. Matching the second implementation confirms the arithmetic order. It does not make a tolerance miss disappear.",
            "",
            "| Checkpoint | Kernel | Elements | Relative L2 to FP32 | Flagged | Matched independent BF16 output | Max error / sum of magnitudes |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, runs in checks.items():
        if "sustained" not in runs["flydsl"]:
            continue
        pair = runs["flydsl"]["sustained"]["base"]
        for tag in ("base", "tuned"):
            e = pair["errors"][tag]
            count = e["flagged"]
            value = f"{e['max_error_over_abs_sum']:.3g}" if count else "—"
            match = f"{e['matched']}/{count}" if count else "—"
            lines.append(
                f"| {key} | {tag} | {e['checked']:,} | {e['relative_l2']:.6f} | {count} | {match} | {value} |"
            )
    lines.extend(
        [
            "",
            "## Isolated vLLM linear kernels",
            "",
            "This comparison calls each vLLM kernel through its layer interface on rotating copies of a checkpoint projection. It uses the common 20-count grid. The CSV includes extra trace lengths. Percentages use the W8A16 roofline and speedups compare against the BF16 Torch fallback. The table shows geometric means and the worst relative L2 error against FP32.",
            "",
            "| Checkpoint | Cases | Faster than Torch | FlyDSL % | Speedup | Max Torch error | Max FlyDSL error |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in (*MODELS, "All"):
        sub = [
            r
            for r in rows
            if r["m"] in MS and (key == "All" or r["key"].startswith(key + "."))
        ]
        wins = sum(r["speedup"] > 1 for r in sub)
        pct = geometric_mean(r["flydsl_pct"] for r in sub)
        gain = geometric_mean(r["speedup"] for r in sub)
        t, f = (max(r[k] for r in sub) for k in ("torch_rel_l2", "flydsl_rel_l2"))
        lines.append(
            f"| {key} | {len(sub)} | {wins} | {pct:.1f}% | {gain:.3f}× | {t:.5f} | {f:.5f} |"
        )
    lines.extend(
        [
            "",
            "### One-time weight preparation",
            "",
            "These estimates sum the median time to process each representative weight times its layer count. Both versions start from a transposed view of the same FP8 checkpoint rows and expanded channel scales on the GPU. The synchronized wall timer includes the loader's parameter replacement, validation and packing or conversion. It excludes file access, input construction, model setup, JIT and graph capture. The harness checks every packed byte and every scale before timing the forward calls.",
            "",
            "| Model | Torch processing ms | FlyDSL processing ms | Torch / FlyDSL |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key in MODELS:
        samples = [r for r in rows if r["m"] == 1 and r["key"].startswith(key + ".")]
        a, b = (
            sum(r[k] * CASES[r["key"]]["layers"] for r in samples) / 1000
            for k in ("torch_prepare_us", "flydsl_prepare_us")
        )
        lines.append(f"| {key} | {a:.2f} | {b:.2f} | {a / b:.3f}× |")
    lines.extend(
        [
            "",
            "### Large prefill checks",
            "",
            (
                "The vLLM operator splits long inputs into launches of at most 8,192 rows. "
                "These one-hot checks exceed the 2 GiB limit on the input or the output. "
                "They verify every output against the corresponding FP8 weight and scale. "
                "A ratio of one uses the full FP32 tolerance. These calls are untimed."
            ),
            "",
            "| Projection | M | Input bytes | Output bytes | Values checked | Worst ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key, m in (("gran.gate_up", 16385), ("gran.down", 32769)):
        check = data["layers"]["large_prefills"][key]
        case = CASES[key]
        assert check["m"] == m and 0 <= check["ratio"] <= 1
        assert check["input_bytes"] == 2 * m * case["k"]
        assert check["output_bytes"] == 2 * m * case["n"]
        assert max(check["input_bytes"], check["output_bytes"]) >= 2**31
        lines.append(
            f"| {key} | {m:,} | {check['input_bytes']:,} | {check['output_bytes']:,} | "
            f"{m * case['n']:,} | {check['ratio']:.5f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", type=Path)
    p.add_argument("--runs", nargs="+", type=Path)
    p.add_argument("--evals", nargs="+", type=Path, default=[])
    p.add_argument("--batches", nargs="+", type=Path, default=[])
    args = p.parse_args()
    if args.layers:
        assert args.runs
        data = {
            "layers": json.loads(args.layers.read_text()),
            "runs": [json.loads(path.read_text()) for path in args.runs],
            "evals": [json.loads(path.read_text()) for path in args.evals],
            "batches": [json.loads(path.read_text()) for path in args.batches],
        }
    else:
        data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    rows = list(layer_results(data["layers"]))
    summary = report(data, rows)
    if args.layers:
        payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
        ARCHIVE.write_bytes(gzip.compress(payload, mtime=0))
    (RESULTS / "vllm.md").write_text(summary)
    with (RESULTS / "vllm.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}
            )


if __name__ == "__main__":
    main()
