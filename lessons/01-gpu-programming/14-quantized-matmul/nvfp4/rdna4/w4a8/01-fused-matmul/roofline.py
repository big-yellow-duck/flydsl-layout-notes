"""Summarize the two R9700 sweeps. Optionally embed their GEMM winners."""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = (
    "vgpr_spill_count",
    "sgpr_spill_count",
    "private_segment_fixed_size",
    "scratch_ops",
)
# AMD R9700 specifications, dense FP8 and decimal GDDR6 bandwidth.
PEAK_TFLOPS = 383
BANDWIDTH_GBS = 640


def winners(folder):
    for projection, n, k in (("down", 5120, 17408), ("gate", 17408, 5120)):
        with (folder / f"{projection}.csv").open() as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames[4 : reader.fieldnames.index("vgpr_count")]
            rows = list(reader)
        for m in (1, 16, 128, 512):
            chunk = [r for r in rows if int(r["m"]) == m]
            if any((int(r["n"]), int(r["k"])) != (n, k) for r in chunk):
                raise ValueError("Wrong projection in input CSV")

            def schedule(row, fields=fields):
                return tuple(row[key] for key in fields)

            valid = [
                r
                for r in chunk
                if r["status"] == "ok" and not any(int(r[x]) for x in CHECKS)
            ]
            panels = [r for r in valid if r["prepared"] == "1"]
            pipelines = {schedule(r): r for r in valid if r["prepared"] == "0"}
            if not panels:
                raise ValueError(f"No valid {projection} M={m} timings")
            base = panels[0]
            best = min(panels, key=lambda r: float(r["us"]))
            ops = 2 * m * n * k
            size = m * k + n * k // 2 + n * k // 16 + 4 + 2 * m * n
            intensity = ops / size
            roof = min(PEAK_TFLOPS, intensity * BANDWIDTH_GBS / 1000)
            perf = ops / float(best["us"]) / 1e6
            yield dict(
                projection=projection,
                m=m,
                n=n,
                k=k,
                baseline_us=base["us"],
                us=best["us"],
                baseline_pipeline_us=pipelines[schedule(base)]["us"],
                pipeline_us=pipelines[schedule(best)]["us"],
                intensity=round(intensity, 3),
                roof_tflops=round(roof, 3),
                baseline_tflops=round(ops / float(base["us"]) / 1e6, 3),
                tflops=round(perf, 3),
                pct_roof=round(100 * perf / roof, 1),
                vgprs=best["vgpr_count"],
                sgprs=best["sgpr_count"],
                **{x: best[x] for x in fields},
            )


def embed(rows):
    from dataclasses import asdict

    from solution import PRESETS, NvFp4GemmConfig

    defaults = asdict(NvFp4GemmConfig())
    lines = ["# fmt: off", "# BEGIN R9700 PRESETS", "PRESETS = {"]
    # The short sweep covers only four M values. Keep the other audited shapes.
    updates = {(r["m"], r["n"], r["k"]): r for r in rows}
    for shape, preset in sorted(PRESETS.items()):
        if shape not in updates:
            row = {key: str(val) for key, val in asdict(preset).items()}
        else:
            row = updates[shape]
        args = []
        for key, value in defaults.items():
            raw = row[key]
            if type(value) is bool:
                if raw not in ("True", "False"):
                    raise ValueError("Expected boolean field")
                x = raw == "True"
            else:
                x = type(value)(raw)
            if x != value:
                args.append(f"{key}={x!r}")
        lines.append(f"    {shape}: NvFp4GemmConfig(")
        lines.extend(f"        {arg}," for arg in args)
        lines.append("    ),")
    lines.extend(["}", "# END R9700 PRESETS", "# fmt: on"])
    for name in ("solution.py", "practice.py"):
        path = ROOT / name
        source = path.read_text()
        i = source.index("# fmt: off\n# BEGIN R9700 PRESETS")
        j = source.index("# fmt: on", i) + len("# fmt: on")
        path.write_text(source[:i] + "\n".join(lines) + source[j:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--presets", action="store_true", help="update both standalone scripts"
    )
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    rows = list(winners(args.results))
    with (args.results / "roofline.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.presets:
        embed(rows)
