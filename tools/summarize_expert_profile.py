"""Pair rocprofv3 counters with --profile metadata from the BF16 MoE tools."""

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
    include_fused = any(
        "fuse_rows" in schedule
        for case in report["cases"].values()
        for schedule in case.get("schedules", {}).values()
    )
    for label, case in report["cases"].items():
        for name in case.get("order", report["order"]):
            triton = name == "vllm-triton"
            sonic = name == "aiter-sonicmoe"
            last = "moe_sum" if triton else "_combine_impl"
            main = "fused_moe_kernel" if triton else "_moe_bf16"
            grouped = name in case.get("schedules", {})
            mixed = "fuse_rows" in case.get("schedules", {}).get(name, {})
            if sonic:
                last = "sonicmoe_token_gather_sum"
                main = "_grouped_gemm_kernel"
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
                worklist = (
                    "_clear_impl",
                    "_count_impl",
                    "_index_impl",
                    "_scatter_impl",
                )
                if sonic:
                    expected = (
                        "sonicmoe_col_partial_sum",
                        "reduce_kernel",
                        "copyBuffer",
                        "sonicmoe_bitmatrix_stage1",
                        "sonicmoe_bitmatrix_stage2",
                        main,
                        "sonicmoe_glu_fwd",
                        main,
                        last,
                    )
                elif mixed:
                    expected = (*worklist, "_fused_batch", main, main, last)
                elif grouped:
                    expected = (*worklist, main, main, last)
                elif len(kernels) == 6:
                    # The fused grid-stride experiment prepares a device worklist.
                    expected = (*worklist, main, last)
                elif len(kernels) == 3:
                    # Counted decode combines preparation in one workgroup.
                    expected = ("_schedule_impl", main, last)
                else:
                    expected = (main, last)
                if (
                    not kernels
                    or last not in kernels[-1]["kernel"]
                    or len(math) != (2 if triton or sonic or grouped else 1)
                    or (not triton and len(kernels) != len(expected))
                ):
                    raise ValueError(
                        f"Unexpected dispatches for {label} {name} {index}"
                    )
                if not triton and any(
                    tag not in entry["kernel"]
                    for tag, entry in zip(expected, kernels, strict=True)
                ):
                    raise ValueError(f"Unexpected kernel stages for {label} {name}")
                result = {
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
                if "SQ_INSTS_ALL_sum" in kernels[-1]:
                    result.update(
                        projection_waves=sum(k["SQ_WAVES_sum"] for k in math),
                        projection_instructions=sum(
                            k["SQ_INSTS_ALL_sum"] for k in math
                        ),
                        projection_wave_cycles=sum(
                            k["SQ_WAVE_CYCLES_sum"] for k in math
                        ),
                        total_instructions=sum(k["SQ_INSTS_ALL_sum"] for k in kernels),
                    )
                    for label_prefix, projection in zip(
                        ("first", "second"), math, strict=False
                    ):
                        result[f"{label_prefix}_projection_instructions"] = projection[
                            "SQ_INSTS_ALL_sum"
                        ]
                        result[f"{label_prefix}_projection_wave_cycles"] = projection[
                            "SQ_WAVE_CYCLES_sum"
                        ]
                    if len(math) == 1:
                        result.update(
                            second_projection_instructions="",
                            second_projection_wave_cycles="",
                        )
                if include_fused:
                    # Keep the two grouped projections comparable with prefill.
                    # The extra workgroup grid also contributes to the totals.
                    fused = kernels[len(worklist)] if mixed else {}
                    result.update(
                        fused_threads=fused.get("threads", ""),
                        fused_vgprs=fused.get("vgprs", ""),
                        fused_lds_bytes=fused.get("lds", ""),
                        fused_fetch_kib=fused.get("FETCH_SIZE", ""),
                        fused_waves=fused.get("SQ_WAVES_sum", ""),
                    )
                if "SQ_INSTS_ALL_sum" in kernels[-1]:
                    result.update(
                        reduction_instructions=kernels[-1]["SQ_INSTS_ALL_sum"],
                        reduction_wave_cycles=kernels[-1]["SQ_WAVE_CYCLES_sum"],
                    )
                yield result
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
