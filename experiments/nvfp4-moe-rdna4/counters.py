"""Check per-call GL2 reads and retain uncalibrated raw write counters."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from common import SHAPES, append, digest
from tune import rows

FETCH = "FETCH_SIZE"
ALL_WRITES = "GL2C_EA_WRREQ_sum"
FULL_WRITES = "GL2C_EA_WRREQ_64B_sum"
PROFILES = {"read": (FETCH,), "write": (ALL_WRITES, FULL_WRITES)}


def calls(file, fields):
    dispatches = defaultdict(dict)
    with file.open() as f:
        for row in csv.DictReader(f):
            dispatch = dispatches[int(row["Dispatch_Id"])]
            name = row["Kernel_Name"]
            grid = int(row["Grid_Size"])
            info = (name, grid)
            if dispatch.setdefault("kernel", info) != info:
                raise ValueError("Inconsistent kernel data")
            counter = row["Counter_Name"]
            assert counter in fields and counter not in dispatch
            value = float(row["Counter_Value"])
            assert math.isfinite(value) and value >= 0
            dispatch[counter] = value
    result = []
    current = []
    for index in sorted(dispatches):
        dispatch = dispatches[index]
        name, grid = dispatch.pop("kernel")
        assert set(dispatch) == set(fields)
        if "_boundary_impl" in name:
            assert current and grid == 32
            result.append(current)
            current = []
        else:
            current.append((name, grid, *(dispatch[k] for k in fields)))
    if current:
        raise ValueError(f"Missing the last counter delimiter in {file}")
    return result


def combine(reads, writes):
    result = []
    for a, b in zip(reads, writes, strict=True):
        name, grid, fetch = a
        other, size, n, full = b
        assert (name, grid) == (other, size)
        assert 0 <= full <= n
        result.append((name, grid, fetch, n, full))
    return result


def summarize(r):
    h, i, _, s = SHAPES[r["model"]]
    m = r["m"]
    # The SDK's gfx1201 FETCH_SIZE expression returns KiB. Omit the final
    # BF16 output from the read-only lower bound. Do not combine reads
    # with the write events, which fail the known-size stream control.
    active = r["active"]
    ideal = active * (3 * h * i * 9 // 16 + 8) + 4 * m * h + 8 * m * s
    reads = median(sum(v[2] * 1024 for v in trial) for trial in r["samples"])
    ideal_read = ideal - 2 * m * h
    # A small output may remain cached. A full bank must still produce reads.
    if reads == 0:
        raise RuntimeError(
            f"{r['label']} has a zero read total. Check the profiling state of the measured GPU."
        )
    return {
        "ideal_bytes": ideal,
        "read_bytes": reads,
        "ideal_read_bytes": ideal_read,
        "read_ratio": reads / ideal_read,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists() or not __debug__:
        raise ValueError("Use a new file and enable Python assertions")
    d = args.directory
    cases = {}
    data = {}
    for tag, fields in PROFILES.items():
        f = d / tag / "layer_counter_collection.csv"
        data[tag] = iter(calls(f, fields))
        records = rows(d / (tag + ".jsonl"))
        cases[tag] = next(records), list(records)
    header, examples = cases["read"]
    assert cases["write"][0] == header
    append(
        args.out,
        header
        | {
            "collector": digest(__file__),
            "write_events": "uncalibrated",
            "fields": ["kernel", "grid", FETCH, ALL_WRITES, FULL_WRITES],
        },
    )
    for item, other in zip(examples, cases["write"][1], strict=True):
        check = item.pop("checks")
        alt = other.pop("checks")
        assert other == item
        samples = [
            combine(next(data["read"]), next(data["write"]))
            for _ in range(header["rounds"])
        ]
        record = item | {"checks": [check, alt], "samples": samples}
        record.update(summarize(record))
        print(record["label"], len(samples[0]), round(record["read_ratio"], 3))
        append(args.out, record)
    assert all(not list(stream) for stream in data.values())


if __name__ == "__main__":
    main()
