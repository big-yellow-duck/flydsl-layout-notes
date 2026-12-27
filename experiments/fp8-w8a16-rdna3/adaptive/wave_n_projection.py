"""Check every row count selected by the experimental N-group dispatcher."""

import json
from statistics import geometric_mean

import torch
from grouped import matmul_fp8, prepare_grouped
from once import (
    ORIGINAL,
    REVISION,
    ROTATION,
    SNAPSHOT,
    OncePrepared,
    compare,
    evaluate,
    projection,
)
from wave_n import RESULTS, TESTS

SEEDS = (1789, 4721, 8111)
PAIRS = (
    ("03", "grouped"),
    ("plain", "grouped"),
    ("plain", "rotated-grouped"),
    ("grouped", "rotated-grouped"),
)


def compare_range(samples):
    return {
        f"{x}/{y}": compare(samples, x, y, TESTS)
        for a, b in PAIRS
        for x, y in ((a, b), (b, a))
    }


def benchmark():
    weights = [projection("out", SNAPSHOT, i) for i in range(ROTATION)]
    grouped = [prepare_grouped(b) for b, _ in weights]
    rotated = [prepare_grouped(b, rotated=True) for b, _ in weights]
    plain = [OncePrepared(**vars(w)) for w in grouped]
    for base, trial in zip(plain, grouped, strict=True):
        assert base.data is trial.data
        assert all(
            base.schedule(m) == trial.schedule(m)
            for m in (1, 8, 16, 32, 65, 128, 512, 2048)
        )
    paths = {
        "03": (ORIGINAL, [b for b, _ in weights]),
        "plain": (matmul_fp8, plain),
        "grouped": (matmul_fp8, grouped),
        "rotated-grouped": (matmul_fp8, rotated),
    }
    record = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "revision": REVISION,
        "shape": list(weights[0][0].shape),
        "seeds": SEEDS,
        "tests": TESTS,
        "rotation": ROTATION,
        "tile": vars(grouped[0].schedule(33)),
        "cases": {},
    }
    for m in range(33, 65):
        assert vars(grouped[0].schedule(m)) == record["tile"]
        row = evaluate(weights, paths, m, True, seeds=SEEDS)
        row["comparisons"] = compare_range(row["samples_us"])
        print(
            m,
            {
                f"{a}/{b}": round(row["comparisons"][f"{a}/{b}"]["paired_median"], 4)
                for a, b in PAIRS
            },
            flush=True,
        )
        record["cases"][m] = row
    RESULTS.mkdir(exist_ok=True, parents=True)
    (RESULTS / "out-range.json").write_text(json.dumps(record, indent=2) + "\n")


def summary():
    cases = json.loads((RESULTS / "out-range.json").read_text())["cases"]
    assert list(map(int, cases)) == list(range(33, 65))
    for row in cases.values():
        assert row["comparisons"] == compare_range(row["samples_us"])
    for a, b in PAIRS:
        stats = [row["comparisons"][f"{a}/{b}"] for row in cases.values()]
        ratios = [r["paired_median"] for r in stats]
        print(
            a,
            b,
            geometric_mean(ratios),
            min(ratios),
            max(ratios),
            sum(r["win"] for r in stats),
        )
    return len(cases) * 2 * len(PAIRS)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    benchmark()
    summary()
