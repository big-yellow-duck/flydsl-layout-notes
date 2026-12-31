"""Try shared wave reductions and staged-A in the pitched two-output grid."""

from collections import Counter, defaultdict
import argparse, json, csv
from random import Random

from pair_wide import RUNS, load, dump, packed, freeze
from lab1201.pair.private_plan import local_k


def stages():
    # Stage-A's activation and weight fragments dominate the register budget.
    # Start with the binaries that are already spill free for this physical GPU.
    entries = {}
    with (RUNS / "isa_addons.csv").open() as f:
        for r in csv.DictReader(f):
            if (
                r["kernel"] != "stage_a"
                or int(r["scratch"])
                or int(r["private_segment_fixed_size"])
                or r["key"].split("/")[3] != "2048"
            ):
                continue
            entries.setdefault(r["spec"], json.loads(r["spec"]))
    return list(entries.values())


def generate(base):
    all_stages = stages()
    from lab1100.rdna_linear.paired import prepare

    tasks = {}
    pilots = {}
    for key in load(base + "_search"):
        shape = tuple(map(int, key.split("/")[1:]))
        m, n, aux, k, p, _ = shape
        if m < 4:
            continue
        candidates = defaultdict(list)
        for cfg in local_k(m, aux):
            candidates["local_k"].append(cfg)
            if cfg.get("shift", 0) == 0:
                candidates["local_k"].append(dict(cfg, right_cache_modifier=6))
        for v in all_stages:
            if v["tile_m"] > max(16, m) or m > 4 * v["tile_m"] or n % v["tile_n"]:
                continue
            candidates["stage_a"].append(v)
        chosen = {}
        sample = []
        for kind, vals in candidates.items():
            rng = Random(403317 + m + n)
            rng.shuffle(vals)
            total = 14 if m < 16 else 32
            pilot = []
            for idx, cfg in enumerate(vals[:total]):
                for order in [1, 0, 2] if base == "dual" and idx % 6 == 0 else [0, 1]:
                    spec = {"config": cfg, "order": order}
                    try:
                        plan = prepare(shape, spec)
                    except (ValueError, KeyError, TypeError):
                        continue
                    if plan in chosen:
                        continue
                    chosen[plan] = spec
                    pilot.append(spec)
            if pilot:
                sample += pilot[:: max(1, len(pilot) // 4)][:4]
        if chosen:
            tasks[key] = list(chosen.values())
            if m in (8, 32, 128):
                pilots[key] = sample
    print(base, Counter(v["config"]["kernel"] for vs in tasks.values() for v in vs))
    dump(RUNS / (base + "_extra_sample.json"), pilots)
    dump(RUNS / (base + "_extra_grid.json"), tasks)


def challenge(base):
    finalists = freeze([RUNS / (base + "_extra.jsonl")], keep=3)
    assert finalists.keys() == load(base + "_extra_grid").keys()
    incumbent = load(base + "_after_wide")
    for key, options in finalists.items():
        options.extend(incumbent[key])
        assert len(set(map(packed, options))) == len(options)
    dump(RUNS / (base + "_extra_short.json"), finalists)


def merge(base):
    winners = freeze([RUNS / (base + "_extra_rerun.jsonl")])
    assert winners.keys() == load(base + "_extra_short").keys()
    incumbent = load(base + "_after_wide")
    print(
        "changes",
        Counter(
            opts[0]["config"]["kernel"]
            for key, opts in winners.items()
            if opts != incumbent[key]
        ),
    )
    incumbent.update(winners)
    dump(RUNS / (base + "_final.json"), incumbent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["generate", "challenge", "merge"])
    p.add_argument("base", choices=["dual", "qsa"])
    a = p.parse_args()
    globals()[a.action](a.base)
