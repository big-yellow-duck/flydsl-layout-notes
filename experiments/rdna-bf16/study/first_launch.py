"""Count cold and repeated GPU dispatches with and without a separate compile step.

In a fresh process, collect marker and kernel traces using rocprofv3
--selected-regions --marker-trace --kernel-trace --pmc SQ_WAVES_sum -f csv.
Run this file again with --report PATH pointing to the profile directory.
Only the control changes the compile flag. Numerical outputs must match.
"""

import argparse
import csv
import ctypes
import json
import sys
from collections import defaultdict
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch


def cases(arch):
    import integration
    from integration import gdn

    graph, _ = integration._plans(arch)
    specs = integration._specs(arch, False, "vllm")
    for name in (
        "dot",
        "prefetch",
        "stage_a",
        "split_k",
        "wmma",
        "quadrant",
        "wave_k",
        "strip_down",
        "vector_store",
        "fixed_wmma",
        "row_dot",
        "iterate",
    ):
        sizes = [d for d, spec in specs.items() if spec["kernel"] == name]
        if sizes:
            dims = min(sizes, key=lambda d: d[0] * d[1] * d[2])
            op, cfg = graph[dims]
            yield name, dims, lambda x, w: op(x, w, cfg)
    for family in ("gdn", "qsa"):
        plans = gdn.plans(arch, None, family)
        if plans:
            dims = min(plans)
            yield family, dims, plans[dims]
        elif family == "gdn" and arch == "gfx1151":
            prepare = import_module("lab1100.rdna_linear.paired").prepare
            dims = (1, 12288, 64, 2048, 2112, 2112)
            spec = dict(
                config=dict(
                    kernel="stripe",
                    waves=2,
                    cols=1,
                    cache=6,
                    hot=1,
                    hot_cache=3,
                    parallel=1,
                ),
                order=0,
            )
            yield "gdn_trial", dims, prepare(dims, spec)
    _, heads = integration._plans(arch, source="capped")
    if heads:
        dims = min(heads, key=lambda d: d[0] * d[1] * d[2])
        op, cfg = heads[dims]
        yield "capped", dims, lambda x, w: op(x, w, cfg)


def clear():
    for module, obj in list(sys.modules.items()):
        if module.startswith(
            ("lab1151.rdna_linear.", "lab1100.rdna_linear.", "lab1201.rdna_linear.")
        ):
            for key in (
                "_COMPILED",
                "_COMPILED_STATIC",
                "_REDUCTIONS",
                "_PLANS",
                "_WORKSPACE_PLANS",
            ):
                state = vars(obj).get(key)
                if isinstance(state, dict):
                    state.clear()


def profile():
    import torch
    import flydsl.compiler as flyc

    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    torch.manual_seed(713891)
    build = flyc.compile

    @contextmanager
    def region(name):
        torch.cuda.synchronize()
        lib.roctxProfilerResume(0)
        lib.roctxRangePushA(name.encode())
        try:
            yield
            torch.cuda.synchronize()
        finally:
            lib.roctxRangePop()
            lib.roctxProfilerPause(0)

    def matrix(m, k, pitch):
        return torch.randn((m, pitch), device="cuda", dtype=torch.bfloat16)[:, :k]

    count = 0
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for name, dims, op in cases(arch):
            count += 1
            m, n, *other = dims
            if len(other) == 2:
                k, s = other
                args = (matrix(m, k, k), matrix(n, k, s))
            else:
                aux, k, s, t = other
                args = (matrix(m, k, k), matrix(n, k, s), matrix(aux, k, t))
            reference = None
            for policy in ("old", "new"):
                clear()

                def compile_step(fn, *args, compile_only=False):
                    assert compile_only
                    # The fully static wrapper has always compiled separately.
                    flag = policy == "new" or torch.is_tensor(args[0])
                    return build(fn, *args, compile_only=flag)

                with patch.object(flyc, "compile", side_effect=compile_step) as guard:
                    for stage in ("cold", "hot"):
                        before = guard.call_count
                        with region(f"first/{arch}/{name}/{policy}/{stage}"):
                            result = op(*args)
                        assert (guard.call_count > before) == (stage == "cold")
                        if reference is None:
                            reference = result
                        torch.testing.assert_close(result, reference, rtol=0, atol=0)
            print(arch, name, dims)
    assert count >= 2


def report(folder):
    def items(kind):
        (path,) = folder.rglob("*_" + kind + ".csv")
        with path.open() as f:
            return list(csv.DictReader(f))

    regions = {
        r["Correlation_Id"]: r["Function"].split("/")[1:]
        for r in items("marker_api_trace")
        if r["Function"].startswith("first/")
    }
    kernels = {r["Dispatch_Id"]: r for r in items("kernel_trace")}
    by = defaultdict(lambda: defaultdict(list))
    for row in items("counter_collection"):
        if row["Counter_Name"] != "SQ_WAVES_sum":
            continue
        arch, name, policy, stage = regions[row["Correlation_Id"]]
        geom = kernels[row["Dispatch_Id"]]
        assert float(row["Counter_Value"]) * 32 == int(row["Grid_Size"])
        by[arch, name][policy + "_" + stage].append(
            (geom["Kernel_Name"], row["Grid_Size"], row["Workgroup_Size"])
        )
    assert by and len(regions) == len(by) * 4
    records = []
    for (arch, name), v in sorted(by.items()):
        assert v["new_hot"] == v["new_cold"] == v["old_hot"]
        assert v["new_hot"] and len(v["new_hot"]) == (2 if name == "split_k" else 1)
        assert v["old_cold"] in (
            v["new_cold"],
            [k for k in v["new_cold"] for _ in range(2)],
        )
        print(
            arch,
            name,
            "cold",
            len(v["old_cold"]),
            "->",
            len(v["new_cold"]),
            "hot",
            len(v["new_hot"]),
        )
        records.append(
            dict(
                arch=arch,
                family=name,
                **{k: len(a) for k, a in v.items()},
                geometry=json.dumps(v["new_cold"]),
            )
        )
    with (folder / "first_launch.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        report(a.report)
    else:
        profile()
