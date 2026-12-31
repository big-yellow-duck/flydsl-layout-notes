"""Validate the narrow standalone kernel against screened instruction streams."""

import argparse
import json

from .followup import scalar
from .report import comparisons, read
from .targets import ROOT, case_key, controls, write


def compact(spec):
    if spec.get("width") not in (44, 54) or spec["kernel"] != "epilogue":
        return None
    if any(
        spec.get(k, 0)
        for k in (
            "exchange",
            "group_n",
            "rotate",
            "direct",
            "fast_rne",
            "left_cache_modifier",
        )
    ):
        return None
    if tuple(
        spec[k]
        for k in (
            "group_tile_m",
            "group_tile_n",
            "stage_k",
            "waves_m",
            "waves_n",
            "stages",
            "schedule",
            "right_cache_modifier",
            "pad",
        )
    ) != (64, 128, 64, 2, 2, 1, 0, 0, -1):
        return None
    if spec.get("specialize", 0) != 2 or spec["group_m"] not in (1, 2, 4):
        return None
    if spec.get("store_cache", 3) not in (0, 3):
        return None
    return {
        "kernel": "vector_store",
        "group_m": spec["group_m"],
        "store_cache": spec.get("store_cache", 3),
        "permute_load": spec["width"] == 44,
    }


def plans():
    combined = {}
    for name in ("direct_shortlist", "long_shortlist"):
        table = json.loads((ROOT / (name + ".json")).read_bytes())
        for key, specs in table.items():
            matches = [(opt, v) for opt in specs if (v := compact(opt)) is not None]
            for opt, cfg in matches:
                current = combined.setdefault(key, [])
                if not any(c == cfg for _, c in current):
                    current.append((opt, cfg))
    pairs = json.loads((ROOT / "pair_hold.json").read_bytes())
    for key, (opt, *_) in pairs.items():
        combined[key].append((opt, pair(opt)))
    scheduled = json.loads((ROOT / "frozen.json").read_bytes())
    for key, (opt, *_) in scheduled.items():
        if opt["schedule"]:
            combined[key].append((opt, pipeline(opt)))
    return combined


def pair(spec):
    assert spec["kernel"] == "epilogue" and spec["width"] == 22
    return {
        "kernel": "vector_store",
        "exchange": True,
        "group_tile_m": spec["group_tile_m"],
        "stage_k": spec["stage_k"],
        "group_m": spec["group_m"],
        "specialize": spec.get("specialize", 0),
    }


def pipeline(spec):
    assert spec["kernel"] == "epilogue" and spec["schedule"] in (1, 8)
    return {
        "kernel": "vector_store",
        "permute_load": spec["width"] == 44,
        **{
            k: spec[k]
            for k in (
                "group_m",
                "stage_k",
                "group_tile_m",
                "specialize",
                "schedule",
                "store_cache",
            )
        },
    }


def verify():
    known = {}
    for name in ("direct_search_isa", "long_search_isa"):
        for row in read(name):
            cfg = compact(row["spec"])
            if cfg:
                known[row["key"], tuple(sorted(cfg.items()))] = row["stats"]["digest"]
    for row in read("pair_hold_isa"):
        if row["idx"] == 0:
            cfg = pair(row["spec"])
            known[row["key"], tuple(sorted(cfg.items()))] = row["stats"]["digest"]
    for row in read("frozen_isa"):
        if row["idx"] == 0 and row["spec"]["schedule"]:
            cfg = pipeline(row["spec"])
            known[row["key"], tuple(sorted(cfg.items()))] = row["stats"]["digest"]
    count = 0
    for row in read("native_isa"):
        key = row["key"]
        index = tuple(sorted(row["spec"].items()))
        assert row["stats"]["digest"] == known[(key, index)], (key, row["spec"])
        stores = (
            32
            if row["spec"].get("exchange") or row["spec"].get("group_tile_m") == 256
            else 16
        )
        assert row["stats"]["scratch"] == 0 and row["stats"]["stores"] == stores
        count += 1
    assert count == sum(map(len, plans().values()))
    print(count, "standalone ISA digests equal screened variants")


def reference(key, spec):
    refs = controls(key)
    corr = scalar(key, spec)
    if corr not in refs:
        refs.insert(0, corr)
    return refs


def freeze(name):
    plan = {}
    for row in read(name):
        key = row["route"]
        ranked = []
        for i, s in enumerate(row["specs"]):
            if not isinstance(s, dict) or compact(s) is None:
                continue
            candidate = comparisons(row, i)
            ranked.append(candidate)
        if not ranked:
            continue
        best = max(ranked, key=lambda v: v["score"])
        spec = best["spec"]
        print(key, "screen minimum", round(100 * best["score"], 2), compact(spec))
        # Cover all eight HC-up sizes and any other projection with a
        # plausible win over stock, stock repeat and the current selector.
        if row["id"] == 111 or best["score"] >= 0.01:
            plan[key] = [compact(spec), *reference(key, spec)]
    assert sum("/8192/256/256" in key for key in plan) == 8
    write("native_hold", plan)


def profile():
    # Profile all native candidates against their actual scalar controls.
    table = json.loads((ROOT / "native_hold.json").read_bytes())
    for source in ("frozen", "pair_hold"):
        for key, (spec, *refs) in json.loads(
            (ROOT / (source + ".json")).read_bytes()
        ).items():
            cfg = (
                pair(spec)
                if source == "pair_hold"
                else (pipeline(spec) if spec["schedule"] else compact(spec))
            )
            if cfg is not None:
                table.setdefault(key, [])
                for c in (cfg, *refs):
                    if c not in table[key]:
                        table[key].append(c)
    write("profile_routes", table)
    key = case_key("111/8192")
    original, *refs = json.loads((ROOT / "frozen.json").read_bytes())[key]
    focus = [compact(original), *refs]
    assert all(spec in table[key] for spec in focus)
    write("focus", {key: focus})


def production():
    table = json.loads((ROOT / "native.json").read_bytes())
    write(
        "deployed",
        {
            key: [v for v in variants if not v.get("schedule")]
            for key, variants in table.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--freeze")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    if args.check:
        verify()
    elif args.freeze:
        freeze(args.freeze)
    elif args.profile:
        profile()
    elif args.production:
        production()
    else:
        d = {key: [cfg for _, cfg in options] for key, options in plans().items()}
        write("native", d)
        # Padded / compact replay independently of the performance runs.
        print(
            " ".join(
                f"{sid}/{m}"
                for sid, ms in (
                    (111, (512, 8192)),
                    (112, (2048,)),
                    (109, (8192,)),
                    (110, (8192,)),
                    (24, (8192,)),
                )
                for m in ms
                if case_key(f"{sid}/{m}") in d
            )
        )
