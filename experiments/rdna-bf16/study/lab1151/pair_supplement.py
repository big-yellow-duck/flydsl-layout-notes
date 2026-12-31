"""Test pair plans at the full-graph batch sizes between 16 and 64."""

from pathlib import Path
import argparse, json, sys
from random import Random
from collections import Counter

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from lab1100.pair_plan import freeze, make_plan, dump, PAIRS

runs = root / "runs"


def load(name):
    return json.loads((runs / (name + ".json")).read_bytes())


def explore(base, prepare, upper=False):
    prefix = "upper" if upper else "pad"
    sizes = (48, 56) if upper else (24, 40)
    source = "capture_wide" if upper else "capture_extra"
    family = "qsa" if base == "qsa" else "gdn"
    jobs = make_plan("gfx1151", 2112, ms=sizes, family=family)
    seeds = make_plan("gfx1151", 2112, ms=(16, 32, 64), family=family)
    for m in sizes:
        for n, aux in PAIRS[family]:
            key = f"gfx1151/{m}/{n}/{aux}/2048/2112/2112"
            choices = jobs.setdefault(key, [])
            for r in (16, 32) if m == 24 else (32, 64):
                choices.extend(seeds.get(f"gfx1151/{r}/{n}/{aux}/2048/2112/2112", []))
    records = list(map(json.loads, (runs / f"{source}.jsonl").read_text().splitlines()))
    rng = Random(263814)
    for key, options in jobs.items():
        shape = tuple(map(int, key.split("/")[1:]))
        m, n, aux, k, *_ = shape
        x = next(
            r
            for r in records
            if r["m"] == m and r["n"] == n and r["k"] == k and r["stride"] == 2112
        )
        controls = {v["group"]: v["us"] for v in x["results"] if v["spec"] == "vllm"}
        ranked = sorted(
            [v for v in x["results"] if isinstance(v["spec"], dict)],
            key=lambda r: r["us"] / controls[r["group"]],
        )
        guesses = []
        for i, entry in enumerate(ranked):
            cfg = entry["spec"].copy()
            if cfg["kernel"] in ("panel", "pipeline", "fixed"):
                if cfg.get("store_cache", 3) != 3:
                    continue
                cfg["kernel"] = "pipeline"
                for attr in ("specialize", "group_n", "store_cache"):
                    cfg.pop(attr, None)
            guesses.extend([dict(config=cfg, order=o) for o in (0, 1, 2)])
        for tag in ["wide_plan", "extra_grid", "extra_short", "tail_grid"]:
            path = runs / f"{base}_{tag}.json"
            if not path.is_file():
                continue
            matching = []
            for candidate, configs in json.loads(path.read_bytes()).items():
                _, items = candidate.split("/", 1)
                r, cols, c, *_ = map(int, items.split("/"))
                if cols == n and r in (16, 32, 64, 128):
                    matching.extend(
                        v for v in configs if "uniform_tail" not in v["config"]
                    )
            rng.shuffle(matching)
            guesses.extend(matching[:220])
        unique = {}
        for spec in guesses + options:
            try:
                plan = prepare(shape, spec)
            except (KeyError, TypeError, ValueError):
                continue
            unique[plan] = spec
        assert unique, key
        jobs[key] = list(unique.values())
        print(key, len(unique), Counter(s["config"]["kernel"] for s in unique.values()))
    assert len(jobs) == 4
    dump(runs / f"{base}_{prefix}_grid.json", jobs)


def nominate(base, prepare, upper=False):
    prefix = "upper" if upper else "pad"
    top = freeze([runs / f"{base}_{prefix}_scan.jsonl"], keep=5)
    assert top.keys() == load(f"{base}_{prefix}_grid").keys()
    for k, candidates in top.items():
        shape = tuple(map(int, k.split("/")[1:]))
        unique = {}
        for spec in candidates:
            for order in range(3):
                attempt = dict(spec, order=order)
                try:
                    plan = prepare(shape, attempt)
                except (KeyError, TypeError, ValueError):
                    continue
                unique[plan] = attempt
        assert unique
        top[k] = list(unique.values())
    dump(runs / f"{base}_{prefix}_short.json", top)


def finalize(base, upper=False):
    prefix = "upper" if upper else "pad"
    winners = freeze([runs / f"{base}_{prefix}_rerun.jsonl"])
    assert winners.keys() == load(f"{base}_{prefix}_grid").keys()
    dump(runs / f"{base}_{prefix}_final.json", winners)


def combine(base, prepare, upper=False):
    """Freeze one candidate at each graph key for independent confirmation."""
    prior = load(base + "_pre_tail")
    tail = load(base + "_tail_final")
    pad = load(base + "_pad_final")
    current = load(base + "_final")
    assert len(prior) == len(tail) == 28 and set(tail) == set(prior)
    assert len(pad) == 4 and not (pad.keys() & tail.keys())
    changed = freeze([runs / (base + "_tail_rerun.jsonl")])
    assert tail == {**prior, **changed}
    assert pad == freeze([runs / (base + "_pad_rerun.jsonl")])
    ready = {**tail, **pad}
    assert current in (prior, ready), "Unexpected change to preliminary plan"
    ms = (*range(1, 9), 16, 24, 32, 40, 64, 128, 256, 512)
    if upper:
        add = load(base + "_upper_final")
        assert current == ready and len(add) == 4
        assert not (ready.keys() & add.keys())
        assert add == freeze([runs / (base + "_upper_rerun.jsonl")])
        ready.update(add)
        ms = (*ms, 48, 56)
    family = "qsa" if base == "qsa" else "gdn"
    assert ready.keys() == make_plan("gfx1151", 2112, ms=ms, family=family).keys()
    for key, candidates in ready.items():
        assert len(candidates) == 1, key
        shape = tuple(map(int, key.split("/")[1:]))
        try:
            prepare(shape, candidates[0])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Worker cannot launch {key} {candidates[0]}") from error
    print(base, len(ready), Counter(v[0]["config"]["kernel"] for v in ready.values()))
    dump(runs / (base + ("_full.json" if upper else "_final.json")), ready)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("explore", "nominate", "finalize", "combine"))
    p.add_argument("base", choices=("dual", "qsa"))
    p.add_argument("--upper", action="store_true")
    a = p.parse_args()
    if a.action == "finalize":
        finalize(a.base, a.upper)
    else:
        from lab1100.rdna_linear.paired import prepare

        globals()[a.action](a.base, prepare, a.upper)
