"""Pair rocprofv3 counters with compare_expert_ownership.py --profile metadata."""

import argparse
import csv
import json
import sys
from pathlib import Path

COUNTERS = ("FETCH_SIZE", "SQ_WAVES_sum", "SQ_INSTS_LDS_sum", "SQ_WAVE_CYCLES_sum")


def dispatches(path):
    groups = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["Dispatch_Id"])
            group = groups.setdefault(key, {})
            group["kernel"] = row["Kernel_Name"]
            group["vgprs"] = int(row["VGPR_Count"])
            group["lds"] = int(row["LDS_Block_Size"])
            group["threads"] = int(row["Workgroup_Size"])
            group[row["Counter_Name"]] = float(row["Counter_Value"])
    for key in sorted(groups):
        yield groups[key]


def summarize(report, path):
    # One measured call ends with the slot reduction. Never infer the number
    # of vLLM launches from a shape, since its alignment path can change.
    data = iter(dispatches(path))
    for label, case in report["cases"].items():
        for name in case.get("order", report["order"]):
            triton = name == "vllm-triton"
            last = "moe_sum" if triton else "_combine_impl"
            main = "fused_moe_kernel" if triton else "_moe_bf16"
            grouped = name in case.get("schedules", {})
            if grouped:
                last = "_moe_bf16"
                main = "_grouped_projection_impl"
            for index in range(report["options"]["profile"]):
                kernels = []
                for entry in data:
                    kernels.append(entry)
                    if last in entry["kernel"]:
                        break
                math = [k for k in kernels if main in k["kernel"]]
                if (
                    not kernels
                    or last not in kernels[-1]["kernel"]
                    or len(math) != (2 if triton or grouped else 1)
                    or (not triton and len(kernels) != (7 if grouped else 2))
                ):
                    raise ValueError(
                        f"Unexpected dispatches for {label} {name} {index}"
                    )
                if grouped:
                    expected = (
                        "_clear_impl",
                        "_count_impl",
                        "_index_impl",
                        "_scatter_impl",
                        main,
                        main,
                        last,
                    )
                    if any(
                        tag not in entry["kernel"]
                        for tag, entry in zip(expected, kernels, strict=True)
                    ):
                        raise ValueError(
                            f"Unexpected prefill stages for {label} {name}"
                        )
                yield {
                    "case": label,
                    "backend": name,
                    "call": index + 1,
                    "launches": len(kernels),
                    "projection_threads": max(k["threads"] for k in math),
                    "projection_lds_bytes": max(k["lds"] for k in math),
                    "projection_vgprs": max(k["vgprs"] for k in math),
                    **{key: sum(k[key] for k in kernels) for key in COUNTERS},
                    "reduction_fetch_kib": kernels[-1]["FETCH_SIZE"],
                    "reduction_waves": kernels[-1]["SQ_WAVES_sum"],
                    "first_projection_fetch_kib": math[0]["FETCH_SIZE"],
                    "first_projection_vgprs": math[0]["vgprs"],
                    "second_projection_fetch_kib": math[1]["FETCH_SIZE"]
                    if len(math) > 1
                    else "",
                    "second_projection_vgprs": math[1]["vgprs"]
                    if len(math) > 1
                    else "",
                }
    if next(data, None) is not None:
        raise ValueError("Unmatched dispatches at the end of the profile")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("counters", type=Path)
    args = parser.parse_args()
    report = json.loads(args.worker.read_text())
    rows = list(summarize(report, args.counters))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
