"""Summarize independently captured graph samples for each lesson and device."""

import csv
import json
import statistics as st
from pathlib import Path


def read():
    for g in (0, 1):
        yield from map(json.loads, Path(f"course-{g}.jsonl").read_text().splitlines())


def write(path, records):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def compare(a, b):
    gains = [100 * (1 - x / y) for x, y in zip(a, b, strict=True)]
    return (
        round(100 * (1 - st.median(a) / st.median(b)), 3),
        round(st.median(gains), 3),
        sum(x > 0 for x in gains),
    )


def export():
    rows = []
    for r in read():
        for mode in ["t", "cold"]:
            t = r[mode]
            for key, ref in [("l17", "l16"), ("l18", "l17")]:
                if key not in t or ref not in t:
                    continue
                gain, paired, wins = compare(t[key], t[ref])
                v, paired_v, vwins = compare(t[key], t["vllm"])
                intended = (key == "l17" and r["m"] in (4, 5, 8, 16, 32)) or (
                    key == "l18"
                    and r["m"] == 1
                    and r["id"] in (3, 56, 57, 67, 74, 88, 108)
                )
                passed = (
                    min(gain, paired) > 0
                    and wins > 20
                    and min(v, paired_v) >= 1
                    and vwins >= 30
                )
                rows.append(
                    {
                        "lesson": key[1:],
                        "gpu": r["gpu"],
                        "mode": "repeat" if mode == "t" else mode,
                        "shape_id": r["id"],
                        "m": r["m"],
                        "n": r["n"],
                        "k": r["k"],
                        "declared": int(intended),
                        "passed": int(passed),
                        "previous_us": round(st.median(t[ref]), 4),
                        "vllm_us": round(st.median(t["vllm"]), 4),
                        "lesson_us": round(st.median(t[key]), 4),
                        "previous_saved_pct": gain,
                        "previous_paired_pct": paired,
                        "previous_wins": wins,
                        "vllm_saved_pct": v,
                        "vllm_paired_pct": paired_v,
                        "vllm_wins": vwins,
                        "relative_l2": r["errors"][key],
                    }
                )
    write("course_measurements.csv", rows)
    for lesson in ("17", "18"):
        subset = [r for r in rows if r["lesson"] == lesson and r["declared"]]
        print(lesson, len(subset), sum(r["passed"] for r in subset))


if __name__ == "__main__":
    export()
