"""Compare matched dot and WMMA sweeps. Embed only audited spill-free candidates."""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
CHECKS = (
    "vgpr_spill_count",
    "sgpr_spill_count",
    "private_segment_fixed_size",
    "scratch_ops",
)


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def fastest(rows, shape):
    valid = [
        r
        for r in rows
        if tuple(int(r[x]) for x in ("m", "n", "k")) == shape
        and r["status"] == "ok"
        and not any(int(r[x]) for x in CHECKS)
    ]
    best = min((r for r in valid if r["prepared"] == "1"), key=lambda r: float(r["us"]))
    keys = list(best)[4 : list(best).index("vgpr_count")]
    schedule = {k: best[k] for k in keys}
    pipeline = next(
        r
        for r in valid
        if r["prepared"] == "0" and all(r[k] == v for k, v in schedule.items())
    )
    return best, pipeline["us"], schedule


def compare():
    ceiling = max(float(row["tflops"]) for row in read("peak.csv"))
    for projection, n, k in (("down", 5120, 17408), ("gate", 17408, 5120)):
        dot = read(f"dot-{n}.csv") + read(f"extra-{n}.csv")
        wmma = read(f"wmma-{n}.csv")
        for m in (1, 2, 4, 8, 16):
            shape = (m, n, k)
            d, dp, config = fastest(dot, shape)
            w, wp, _ = fastest(wmma, shape)
            ops = 2 * m * n * k
            size = m * k + n * k // 2 + n * k // 16 + 4 + 2 * m * n
            intensity = ops / size
            roof = min(ceiling, 0.640 * intensity)
            dot_rate = ops / float(d["us"]) / 1e6
            wmma_rate = ops / float(w["us"]) / 1e6
            yield dict(
                projection=projection,
                m=m,
                n=n,
                k=k,
                dot_us=d["us"],
                wmma_us=w["us"],
                dot_pipeline_us=dp,
                wmma_pipeline_us=wp,
                dot_tflops=round(dot_rate, 3),
                wmma_tflops=round(wmma_rate, 3),
                intensity=round(intensity, 3),
                dot_roof=round(roof, 3),
                dot_pct=round(100 * dot_rate / roof, 1),
                wmma_pct=round(100 * wmma_rate / min(383, 0.640 * intensity), 1),
                vgprs=d["vgpr_count"],
                **config,
            )


def embed(rows):
    from dataclasses import fields

    from solution import Config

    presets = ["_PRESETS = {"]
    for row in rows:
        shape = row["m"], row["n"], row["k"]
        args = tuple(int(row[f.name]) for f in fields(Config))
        Config(*args).validate()
        presets.append(f"    {shape}: Config{args},")
    presets.append("}")
    for name in ("solution.py", "practice.py"):
        path = ROOT / name
        source = path.read_text()
        start = source.index("_PRESETS = {")
        end = source.index("# END R9700 PRESETS", start)
        path.write_text(source[:start] + "\n".join(presets) + "\n" + source[end:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", action="store_true")
    args = parser.parse_args()
    rows = list(compare())
    with (DATA / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.presets:
        embed(rows)
