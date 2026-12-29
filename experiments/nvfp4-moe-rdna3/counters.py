"""Join rocprofv3 dispatch counters to the original case and backend names."""

import argparse
import csv
import json
import sys
from itertools import groupby
from pathlib import Path


def launches(path):
    with path.open() as f:
        # Counter packets can finish out of order on the profiling queue.
        records_by_id = sorted(csv.DictReader(f), key=lambda r: int(r["Dispatch_Id"]))
        for _, group in groupby(records_by_id, key=lambda r: r["Dispatch_Id"]):
            records = list(group)
            row = records[0]
            result = {
                "kernel": row["Kernel_Name"],
                "grid": int(row["Grid_Size"]),
                "threads": int(row["Workgroup_Size"]),
                "vgprs": int(row["VGPR_Count"]),
                "scratch": int(row["Scratch_Size"]),
                "lds": int(row["LDS_Block_Size"]),
            }
            for rec in records:
                result[rec["Counter_Name"]] = float(rec["Counter_Value"])
            yield result


def summarize(report, path):
    iterator = launches(path)
    for case in report["cases"]:
        for backend in report["args"]["variants"]:
            for call in range(report["args"]["profile"]):
                regular = light = 0
                for rec in iterator:
                    kernel = rec["kernel"]
                    if kernel.startswith(
                        ("_project_impl", "_gate_impl", "_gate_up_impl", "_down_impl")
                    ):
                        stage = ("gate_up", "down", "tail_down")[regular]
                        regular += 1
                    elif kernel.startswith("_light_impl"):
                        stage = ("light_gate_up", "light_down")[light]
                        light += 1
                    elif kernel.startswith("_tail_impl"):
                        stage = "tail_down"
                    elif kernel.startswith("_moe_nvfp4"):
                        stage = "reduce"
                    elif kernel.startswith("_palette_impl"):
                        stage = "palette"
                    elif kernel.startswith(
                        (
                            "_schedule_impl",
                            "_clear_impl",
                            "_count_impl",
                            "_index_impl",
                            "_scatter_impl",
                        )
                    ):
                        stage = "schedule"
                    else:
                        raise ValueError(f"Unexpected dispatch {kernel}")
                    yield {
                        "case": case,
                        "backend": backend,
                        "call": call + 1,
                        "stage": stage,
                        **rec,
                    }
                    if stage == "reduce":
                        break
                else:
                    raise ValueError(f"Missing reduction for {case}/{backend}")
                if regular not in (2, 3) or light > 2:
                    raise ValueError(f"Incomplete capture for {case}/{backend}")
    if next(iterator, None) is not None:
        raise ValueError("Unexpected trailing dispatches")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("counters", type=Path)
    args = p.parse_args()
    rows = list(summarize(json.loads(args.report.read_text()), args.counters))
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    main()
