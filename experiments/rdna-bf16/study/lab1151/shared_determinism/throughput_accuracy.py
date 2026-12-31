"""Score each held-out continuation once, with the same prefill in each BF16 pair."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

from m8_report import write

D = Path(__file__).resolve().parent
R = D.parents[1] / "lab1201/runs"
PAIR = R / "bf16_repeat"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def score(arch, selectors, prefill, baseline, before, after, changed, lost, gained):
    assert 0 <= lost + gained <= changed <= 465
    assert after - before == gained - lost
    return {
        "arch": arch,
        "other_selectors": selectors,
        "shared_prefill": prefill,
        "baseline": baseline,
        "candidate": "throughput",
        "positions": 480,
        "prefill_positions": 15,
        "decode_positions": 465,
        "baseline_hits": before,
        "throughput_hits": after,
        "changed_top1": changed,
        "lost": lost,
        "gained": gained,
        "changed_both_wrong": changed - gained - lost,
        "delta_percentage_points": round(100 * (after - before) / 480, 4),
    }


def apu(histories):
    records = read(D / "apu_dpp_bf16_a.jsonl")
    cases = {
        (r["case"], r["arm"]): r
        for r in records
        if r["stage"] == "result" and r["case"].startswith("text_") and r["i"] == 0
    }
    before, after = [], []
    changes = 0
    for h in histories:
        ref = cases[h["name"], "stock"]
        test = cases[h["name"], "throughput"]
        assert ref["digest"] == test["digest"] == h["compact"]
        assert ref["hits"][0] == test["hits"][0] and test["vs_stock"]["changed"][0] == 0
        before.extend(hit for step in ref["hits"] for hit in step)
        after.extend(hit for step in test["hits"] for hit in step)
        changes += sum(test["vs_stock"]["top"])
    assert len(before) == len(after) == 480
    lost = sum(x and not y for x, y in zip(before, after, strict=True))
    gained = sum(y and not x for x, y in zip(before, after, strict=True))
    return score(
        "gfx1151",
        "off",
        "independent",
        "independent",
        sum(before),
        sum(after),
        changes,
        lost,
        gained,
    )


def tp2(histories, tag, prefill, baseline):
    records = read(PAIR / (tag + ".jsonl"))
    body = records[0]["body"]
    name = prefill + "_fast"
    cases = [v for v in records if v.get("first") and v["label"] == name]
    assert len(cases) == 4
    by_batch = {r["batch"]: r for r in cases}
    before = after = changes = lost = gained = 0
    for h in histories:
        r = by_batch[h["batch"]]
        assert r["history"] == h["history"] and r["steps"] == 31
        if baseline == "auto":
            assert body == "selector" and prefill == "fast"
            assert r["original"]["throughput"]["bits_equal"]
            delta = r["original"]["auto"]
        else:
            delta = r["comparisons"][prefill + "_off"]
        assert delta["first"] is None or delta["first"] > 0
        assert len(delta["changes"]) == delta["top1"]
        before += delta["ref_hits"]
        after += delta["test_hits"]
        changes += delta["top1"]
        for item in delta["changes"]:
            assert item["step"] > 0
            lost += item["ref_correct"] and not item["test_correct"]
            gained += item["test_correct"] and not item["ref_correct"]
    if baseline == "auto":
        with (R / "g2_behavior.csv").open(newline="") as f:
            (old,) = [r for r in csv.DictReader(f) if r["source"] == "text"]
        assert int(old["positions"]) == 480 and int(old["changed"]) == changes
        assert round(480 * float(old["mean_stock_correct"])) == before
        assert round(480 * float(old["mean_test_correct"])) == after
    return score(
        "gfx1201",
        "on" if body == "selector" else "off",
        "fused" if prefill == "fast" else "independent",
        baseline,
        before,
        after,
        changes,
        lost,
        gained,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    histories = read(PAIR / "histories.jsonl")
    assert sorted(h["batch"] for h in histories) == [1, 2, 4, 8]
    data = [apu(histories)]
    for tag in ("bfr_graph_n0", "bfr_graph_s0"):
        for pf in ("off", "fast"):
            data.append(tp2(histories, tag, pf, "independent"))
    data.append(tp2(histories, "bfr_graph_s0", "fast", "auto"))
    write(D / "throughput_accuracy.csv", data, args.verify)
    print(len(data), "matched BF16 comparisons on the same 480 text positions")
