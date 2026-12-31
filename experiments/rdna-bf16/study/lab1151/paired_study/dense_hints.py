"""Suggest isolated WMMA trials from bit-matched paired projection screens.

Scores are for the pair, including its auxiliary. The output is a search
input, never a dense selector or evidence about individual GEMM speed.
"""

import argparse
from statistics import median

from review import F, R, csv_out, load, packed, rank, save


def primary(m, config):
    kind = config["kernel"]
    if kind == "fixed_wmma":
        result = {k: v for k, v in config.items() if k != "specialize"}
    elif kind == "hybrid_pair":
        result = config["main"].copy()
    elif kind == "staggered_pair":
        c = config["main"]
        result = {
            "group_tile_m": c["bm"],
            "group_tile_n": c["bn"],
            "stage_k": c["bk"],
            "waves_m": c["wm"],
            "waves_n": c["wn"],
            "direct": c["direct"],
            "group_m": c["group"],
            "stages": c["stages"],
            "schedule": c["schedule"],
            "pad": -1,
            "left_cache_modifier": 0,
            "right_cache_modifier": c["cache"],
            "rotate_axis": 2,
            "rotate": 128 // c["bk"],
            "store_cache": 0,
        }
    else:
        return None
    if m <= 16 and result.get("rotate_axis", 0) == 0:
        assert result["group_m"] == 1 and result["group_tile_m"] >= m
        result["rotate_axis"] = 2
    result["kernel"] = "wmma_schedule"
    assert result["stage_k"] * result.get("rotate", 0) == 128
    return result


def hints(output, sources, count):
    proposed = {}
    records = []
    for src in sources:
        screens = [
            load(
                F / f"{src}{i}.jsonl",
                F / f"{src}.valid.json",
                R / "isa_base/routes.json",
                False,
            )
            for i in range(2)
        ]
        for key in screens[0]:
            pair = [r[key] for r in screens]
            m, n, _, k, pitch, _ = pair[0]["shape"]
            if src == "joined" and m > 16:
                continue
            dense = f"gfx1151/{m}/{n}/{k}/{pitch}"
            candidates = []
            for i, spec in enumerate(pair[0]["specs"], 3):
                if any(r["bits"][i][0] for r in pair):
                    continue
                config = primary(m, spec["config"])
                if config is None:
                    continue
                ranks = [rank(r, i) for r in pair]
                score = 0.75 * min(ranks) + 0.25 * median(ranks)
                candidates.append((score, i, config))
            unique = {}
            for score, i, config in sorted(candidates, reverse=True):
                signature = packed(config)
                if signature in unique:
                    continue
                unique[signature] = config
                records.append(
                    {
                        "dense": dense,
                        "paired": key,
                        "source": src,
                        "candidate": i - 3,
                        "pair_score_pct": 100 * score,
                        "paired_kind": pair[0]["specs"][i - 3]["config"]["kernel"],
                        "primary_bit_differences": sum(r["bits"][i][0] for r in pair),
                        "auxiliary_bit_differences": sum(r["bits"][i][1] for r in pair),
                        "config": signature,
                    }
                )
                if len(unique) == count:
                    break
            if unique:
                proposed[dense] = list(unique.values())
    save(F / f"{output}.json", proposed)
    csv_out(F / f"{output}.csv", records)
    print("Primary proposals", len(proposed), "keys", len(records), "hypotheses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target")
    p.add_argument("sources", nargs="+")
    p.add_argument("--top", type=int, default=3)
    a = p.parse_args()
    hints(a.target, a.sources, a.top)
