"""Summarize same-device calibration and ideal arithmetic bounds for selected cases."""

from pathlib import Path
from collections import defaultdict
import csv, json, statistics, math

root = Path(__file__).resolve().parent


def load(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def calibrations():
    for arch, dev in (("1151", 0), ("1100", 0), ("1100", 1), ("1201", 0), ("1201", 1)):
        lab = root / f"lab{arch}"
        source = {
            "1151": lab / "runs/roofline.jsonl",
            "1100": lab / f"data/work{dev}/roof{dev}.jsonl",
            "1201": lab / f"runs/cache{dev}/roofline.jsonl",
        }[arch]
        compute = (
            lab
            / "runs"
            / ("wave_roof.jsonl" if arch == "1151" else f"wave_roof{dev}.jsonl")
        )
        streams = load(source)
        waves = load(compute)
        assert len(waves) == 12 and len(streams) == 33
        assert all("gfx" + arch in q["device"] for q in streams + waves)
        assert len({r["device"] for r in waves + streams}) == 1
        read = max(
            [r for r in streams if isinstance(r["key"], list)], key=lambda r: r["gbs"]
        )
        copy = next(r for r in streams if r["key"] == "copy")
        square = max([r for r in streams if r["tflops"]], key=lambda r: r["tflops"])
        wave = max(waves, key=lambda r: r["tflops"])
        assert math.isclose(
            read["gbs"], (1 << 30) / statistics.median(read["times"]) / 1e3
        )
        assert math.isclose(
            wave["tflops"],
            2
            * wave["m"]
            * wave["n"]
            * 16
            * wave["times"]
            / statistics.median(wave["samples"])
            / 1e6,
        )
        assert max(r["max_abs_error"] for r in waves) < 0.5
        yield dict(
            arch="gfx" + arch,
            device=dev,
            model={
                "1151": "Radeon 8060S",
                "1100": "Radeon RX 7900 XTX",
                "1201": "Radeon AI PRO R9700",
            }[arch],
            read_gbs=read["gbs"],
            copy_gbs=copy["gbs"],
            square_tflops=square["tflops"],
            wmma_tflops=wave["tflops"],
            read_parameters="/".join(map(str, read["key"])),
            square_n=square["key"][6:],
            wave_tile=f"{wave['tile_m']}x{wave['tile_n']}",
            wave_k=16 * wave["times"],
            read_source=str(source.relative_to(root)),
            compute_source=str(compute.relative_to(root)),
        )


def average():
    d = defaultdict(list)
    for r in calibrations():
        d[r["arch"]].append(r)
    return {
        arch: {
            col: statistics.mean(q[col] for q in rows)
            for col in ("read_gbs", "copy_gbs", "square_tflops", "wmma_tflops")
        }
        for arch, rows in d.items()
    }


def reference(r, stats):
    m, n, k = (int(r[c]) for c in ("m", "n", "k"))
    # Cold data, one logical fetch of each input, all outputs staying resident.
    # Keep store, FP32 conversion, TP and sampling costs out of the denominator.
    transfer = 2 * (n * k + m * k) / (1e3 * stats["read_gbs"])
    math_us = 2 * m * n * k / (1e6 * stats["wmma_tflops"])
    floor = max(transfer, math_us)
    return dict(
        ideal_limit="read" if transfer >= math_us else "WMMA",
        reference_us=round(floor, 4),
        reference_pct=round(100 * floor / float(r["active_us"]), 3),
    )


if __name__ == "__main__":
    data = list(calibrations())
    with (root / "ceilings.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    for r in data:
        print(
            r["arch"],
            r["device"],
            *(
                round(r[k], 2)
                for k in ("read_gbs", "copy_gbs", "square_tflops", "wmma_tflops")
            ),
        )
