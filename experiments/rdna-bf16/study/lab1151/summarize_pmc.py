"""Associate counters with the matching ROCTx range and reject invalid samples."""

import csv, sys, json, collections, statistics, math
from pathlib import Path

root = Path(__file__).resolve().parent / "runs"


def profile_samples(tag, decode, prefix="gemm", *, complete=False):
    p = root / tag

    def rows(f):
        return list(
            csv.DictReader((p / (prefix + "_" + f + ".csv")).read_text().splitlines())
        )

    markers = {
        r["Correlation_Id"]: r["Function"]
        for r in rows("marker_api_trace")
        if r["Domain"] == "MARKER_CORE_RANGE_API"
    }
    grouped = collections.defaultdict(dict)
    invalid = set()
    launches = rows("kernel_trace")
    geometry = {
        r["Dispatch_Id"]: (
            math.prod(int(r["Grid_Size_" + ax]) for ax in "XYZ"),
            math.prod(int(r["Workgroup_Size_" + ax]) for ax in "XYZ"),
        )
        for r in launches
    }
    for row in rows("counter_collection"):
        i, r = decode(markers[row["Correlation_Id"]])
        k = (i, r, row["Dispatch_Id"])
        name = row["Counter_Name"]
        # Some ROCm builds expose wave32 totals without the _sum suffix.
        # The independent grid check below is required under either spelling.
        if name in ("SQ_WAVES", "SQ_INSTS_ALL"):
            name += "_sum"
        v = float(row["Counter_Value"])
        # On this APU GRBM_COUNT can retain the preceding launch's exact
        # value through unrelated dispatches. Drop that channel altogether.
        if name == "GRBM_COUNT":
            continue
        if not 0 <= v < 2**45 or (
            name in ("SQ_WAVES_sum", "SQ_INSTS_ALL_sum") and v == 0
        ):
            invalid.add(k)
        data = grouped[k]
        data["symbol"] = row["Kernel_Name"][:30]
        for col in [
            "Grid_Size",
            "Workgroup_Size",
            "LDS_Block_Size",
            "VGPR_Count",
            "Scratch_Size",
        ]:
            data[col] = int(row[col])
        if name in data and data[name] != v:
            invalid.add(k)
        data[name] = v
    if complete:
        expected = {
            (*decode(markers[r["Correlation_Id"]]), r["Dispatch_Id"]): r
            for r in launches
        }
        if len(expected) != len(launches) or expected.keys() != grouped.keys():
            raise ValueError("Incomplete or duplicate kernel/counter trace")
        for k, launch in expected.items():
            actual = grouped[k]
            if actual["symbol"] != launch["Kernel_Name"][:30] or any(
                actual[label] != int(launch[label])
                for label in ("LDS_Block_Size", "VGPR_Count", "Scratch_Size")
            ):
                invalid.add(k)
    for k, r in grouped.items():
        if (r["Grid_Size"], r["Workgroup_Size"]) != geometry.get(k[2]):
            invalid.add(k)
        if "SQ_WAVES_sum" in r and r["SQ_WAVES_sum"] * 32 != r["Grid_Size"]:
            invalid.add(k)
        if "FETCH_SIZE" in r and r["FETCH_SIZE"] <= 0:
            invalid.add(k)
    # A replay can contain multiple GEMMs or a separate reduction. Reject
    # the entire replay if even one of its constituent dispatches is invalid.
    bad_replays = {k[:2] for k in invalid}
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, r in grouped.items():
        if k[:2] not in bad_replays:
            per[k[0]][k[1]].append(r)
    return grouped, invalid, per


def read(tag):
    p = root / tag
    grouped, invalid, per = profile_samples(
        tag, lambda marker: map(int, marker[1:].split("_"))
    )
    specs = {
        r["tag"]: r
        for r in map(
            json.loads, (root / (tag + "-index.jsonl")).read_text().splitlines()
        )
    }
    out = []
    for i in sorted(per):
        spec = specs[i]["spec"]
        name = spec if isinstance(spec, str) else spec["kernel"]
        row = {
            **specs[i],
            "spec": json.dumps(spec, sort_keys=True),
            "method": name,
            "replays": len(per[i]),
        }
        samples = list(per[i].values())
        row["kernels"] = max(len(v) for v in samples)
        row["symbol"] = " / ".join(r["symbol"] for r in samples[0])
        for col in samples[0][0]:
            if col == "symbol":
                continue
            fn = (
                max
                if col
                in ("Workgroup_Size", "LDS_Block_Size", "VGPR_Count", "Scratch_Size")
                else sum
            )
            row[col] = statistics.median(fn(r[col] for r in s) for s in samples)
        out.append(row)
    print(tag, "dispatches", len(grouped), "rejected", len(invalid), "cases", len(out))
    if not out:
        raise RuntimeError("No valid counter samples in " + tag)
    with (p / "by_shape.csv").open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)
    return out


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        read(tag)
