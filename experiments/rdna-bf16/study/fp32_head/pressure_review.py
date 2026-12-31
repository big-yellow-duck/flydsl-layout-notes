"""Rebuild pressure-study replacements and bind them to both processor controls."""

import csv
import json
from pathlib import Path
from statistics import mean

from integration.bench_heads import result
from .pressure import digest, folder, files, load, nominate, plans, stages
from .report import evidence


def verify():
    offers = nominate()
    assert offers == load(folder / "offers.json")
    assert all(load(folder / (n + ".json")) == d for n, d in plans(offers).items())
    original = {name: load(path) for name, path in files.items()}
    sha = digest(Path(__file__).with_name("pressure.py"))
    groups = {}
    for stage in stages:
        caps = stage != "plain"
        proposed = "keep" if stage == "keep" else "proposal" if caps else "plain"
        table = load(folder / (proposed + ".json"))
        sig = digest(folder / (proposed + ".json"))
        prior = files["logits"] if stage == "cap_only" else folder / "new_prior.json"
        incumbent = (
            (original["capped"], digest(files["capped"]))
            if stage in ("cap_only", "joint")
            else None
        )
        comparisons = []
        for i in (0, 1):
            sample = evidence(
                folder / f"{stage}{i}.jsonl",
                "gfx1151",
                sig,
                digest(prior) if caps else None,
                incumbent,
            )
            assert sample.keys() == offers.keys()
            for key, row in sample.items():
                assert (
                    row["offers_sha"] == digest(folder / "offers.json")
                    and row["source_sha"] == sha
                )
                assert row["seed"] == (350651, 924713)[i] and row["reverse"] == bool(i)
                assert row["key"] == key == f"gfx1151/{row['m']}/{row['n']}/2304/2304"
                assert (
                    row["k"] == row["stride"] == 2304
                    and row["id"] == {100512: 127, 201024: 128}[row["n"]]
                )
                row["trial_name"] = f"head_pressure/{stage}{i}"
                row["approved"] = row["passed"]
                if caps:
                    assert row["spec"] == dict(table[key], kernel="capped_wmma")
                    assert row["prior"] == load(prior)[key]
                    assert row["incumbent_sha"] == digest(files["capped"])
                    row["approved"] &= (
                        row["stress_relative"] < 2e-5 and row["stress_changed"] == 0
                    )
                else:
                    assert (
                        row["spec"] == table[key]
                        and row["previous"] == original["logits"][key]
                    )
                    assert row["previous_sha"] == digest(files["logits"])
                    block = row["previous_block"]
                    assert all(
                        len(block[q]) == 3
                        and all(
                            len(seq) == row["rounds"] and min(seq) > 0
                            for seq in block[q]
                        )
                        for q in ("cold", "warm")
                    )
                    assert block["summary"] == result(block["cold"], block["warm"])
                    row["approved"] &= all(v["pass"] for v in block["summary"].values())
            comparisons.append(sample)
        groups[stage] = comparisons
    return groups


def decide(groups, key):
    current = {stage: [data[key] for data in pair] for stage, pair in groups.items()}

    def passed(stage):
        return all(v["approved"] for v in current[stage])

    if passed("plain"):
        if passed("joint"):
            return "plain", "joint"
        if passed("keep"):
            return "plain", "keep"
    if passed("cap_only"):
        return None, "cap_only"
    return None, None


def apply(source, a, b, plan):
    groups = verify()
    offers = load(folder / "offers.json")
    original = {k: v for k, v in plan.items() if a[k]["passed"] and b[k]["passed"]}
    assert original == load(files[source])
    held = load(files["logits"])
    records = []
    for key in sorted(offers):
        plain, cap = decide(groups, key)
        if plain:
            held[key] = groups[plain][0][key]["spec"]
        if source == "logits":
            chosen = plain
        else:
            chosen = cap
        for label, comparison in groups.items():
            if (label == "plain") != (source == "logits"):
                continue
            pair = [p[key] for p in comparison]
            for sample, initial in zip(pair, (a[key], b[key]), strict=True):
                assert (
                    sample["device"] == initial["device"]
                    and sample["seed"] != initial["seed"]
                )
            if label == "plain":
                blocks = [row["previous_block"] for row in pair]
            elif label == "keep":
                blocks = [row["blocks"]["prior"] for row in pair]
            else:
                blocks = [row["blocks"]["incumbent"] for row in pair]
            records.append(
                dict(
                    key=key,
                    experiment=label,
                    selected=chosen == label,
                    qualified=all(r["approved"] for r in pair),
                    reference="prior" if label == "keep" else "incumbent",
                    previous_us=mean(
                        r["summary"]["evicted"]["base_us"] for r in blocks
                    ),
                    candidate_us=mean(
                        r["summary"]["evicted"]["fly_us"] for r in blocks
                    ),
                    min_saved_pct=min(
                        q["min_saved_pct"]
                        for r in blocks
                        for q in r["summary"].values()
                    ),
                    changed_top=sum(
                        r["changed_argmax_rows"] + r.get("stress_changed", 0)
                        for r in pair
                    ),
                    max_l2=max(r["relative_l2"] for r in pair),
                    spec=json.dumps(pair[0]["spec"], sort_keys=True),
                )
            )
        if chosen:
            a[key], b[key] = [r[key] for r in groups[chosen]]
            assert a[key]["approved"] and b[key]["approved"]
            plan[key] = a[key]["spec"]
    with (folder / (source + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(
        source,
        "pressure qualifications",
        sum(r["selected"] for r in records),
        "/",
        len(offers),
    )
    return held
