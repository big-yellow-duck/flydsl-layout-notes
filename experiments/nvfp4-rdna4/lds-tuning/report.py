"""Summarize the matched lesson 07 and 08 HIP graphs by selected preset."""

import csv
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def results(projection):
    records = read(f"{projection}_final_times.csv")
    isa = {r["tag"]: r for r in read(f"{projection}_final_isa.csv")}
    for row in isa.values():
        for key in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
        ):
            assert int(row[key]) == 0
    ratios = []
    for m in dict.fromkeys(r["m"] for r in records):
        rows = [r for r in records if r["m"] == m]
        if m == "8196":
            bulk = [r for r in records if r["m"] == "8192"]
            assert isa["16_07"]["isa"] == isa["16_08"]["isa"]
        else:
            bulk = rows
        old, new = [isa[r["tag"]] for r in bulk[:2]]
        changed = old["isa"] != new["isa"]
        assert len(rows) == (10 if changed else 2)
        assert all(
            a["seed"] == b["seed"]
            and a["tag"].endswith("_07")
            and b["tag"].endswith("_08")
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        )
        label = new["lds_mode"] + " K" + new["stage_k"] if changed else "same"
        cells = [m, label]
        for metric in ("raw", "prepared"):
            a, b = (median(float(r[metric]) for r in rows[i::2]) for i in range(2))
            cells.extend(
                [
                    f"{a:.2f}",
                    f"{b:.2f}",
                    f"{100 * (1 - b / a):.2f}%" if changed else "—",
                ]
            )
            if metric == "raw":
                ratios.append(b / a if changed else 1.0)
        print("| " + " | ".join(cells) + " |")
    return ratios


if __name__ == "__main__":
    ratios = []
    for name in ("down", "gate"):
        print(f"### {name.title()}\n")
        print(
            "| M | 08 layout | Raw 07 | Raw 08 | Saved | Prepared 07 | Prepared 08 | Saved |"
        )
        print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        rates = results(name)
        ratios.extend(rates)
        print(
            f"\nGeometric mean raw latency reduction across {len(rates)} shapes is {100 * (1 - geometric_mean(rates)):.2f}%.\n"
        )
    print(
        f"The combined reduction across {len(ratios)} shapes is {100 * (1 - geometric_mean(ratios)):.2f}%."
    )
