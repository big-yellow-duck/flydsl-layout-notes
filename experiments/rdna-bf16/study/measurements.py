"""Normalize each lab's selected, hardware-validated routes without extrapolating."""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from ceilings import average, reference

root = Path(__file__).resolve().parent
labs = {
    "1100": "lab1100/results.csv",
    "1151": "lab1151/runs/reviewed/results.csv",
    "1201": "lab1201/runs/results.csv",
}
heads = {"logits": "fp32", "capped": "capped"}
kinds = {
    "vllm": "",
    "functional": "functional_",
    "mm": "mm_",
    "logits": "logits_",
    "capped": "capped_",
}
with (root / "tuning_shapes.csv").open() as catalog:
    shapes = list(csv.DictReader(catalog))


def live(arch):
    out = {}
    for source, prefix in kinds.items():
        for mode, suffix in (("graph", "routes.json"), ("eager", "eager_routes.json")):
            p = root / ("lab" + arch) / "rdna_linear" / (prefix + suffix)
            if not p.exists():
                continue
            for key, spec in json.loads(p.read_text()).items():
                if key.startswith("gfx" + arch + "/"):
                    out[source, mode, key] = spec
    return out


def num(v):
    return float(v) if v not in (None, "", "None", "nan") else None


def avg(*vs):
    present = [x for x in map(num, vs) if x is not None]
    return statistics.mean(present) if len(present) == len(vs) else None


def extract(arch, r):
    head = r.get("source") in heads
    if arch == "1100" and not head:

        def mean(s):
            return avg(*(r.get(f"gpu{i}_{s}") for i in (0, 1)))

        return (
            r["source"],
            r["selected"] == "1",
            r["config"],
            dict(
                control_us=mean("read_stock_us"),
                active_us=mean("read_chosen_us"),
                warm_control_us=mean("warm_stock_us"),
                warm_active_us=mean("warm_chosen_us"),
                rotate_control_us=mean("rotate_stock_us"),
                rotate_active_us=mean("rotate_chosen_us"),
                rotations=num(r.get("rotation_count")),
                prior_us=mean("read_prior_us"),
                rel_l2_fp32=max(
                    num(r.get(f"gpu{i}_sample_l2_fp32")) or 0 for i in (0, 1)
                )
                or None,
                rel_l2_stock=max(num(r.get(f"gpu{i}_relative_l2")) or 0 for i in (0, 1))
                or None,
                runs=r["evidence"],
                gpus=2,
            ),
        )
    if arch == "1201" and not head:
        source = "functional" if r["baseline"] == "linear" else r["baseline"]
        return (
            source,
            r["selected"] == "True",
            r["retained_config"],
            dict(
                control_us=num(r["cold_baseline_us"]),
                active_us=num(r["cold_dispatch_us"]),
                warm_control_us=num(r["warm_baseline_us"]),
                warm_active_us=num(r["warm_dispatch_us"]),
                rotate_control_us=num(r.get("rotation_stock_us")),
                rotate_active_us=num(r.get("rotation_fly_us")),
                rotations=num(r.get("rotation_count")),
                prior_us=num(r.get("cold_prior_us")),
                rel_l2_fp32=num(r["max_sample_l2_fp32"]),
                rel_l2_stock=num(r["max_relative_l2"]),
                runs=r["run"],
                gpus=int(r["gpus"] or 0),
            ),
        )
    selected = r["status"] == "selected"
    cold = num(r["control_us"])
    layers = int(r["layers"])
    checkpoint = num(r.get("rotation_layers"))
    return (
        r["source"],
        selected,
        r["spec"],
        dict(
            control_us=cold,
            active_us=num(r["dispatch_us"]),
            warm_control_us=num(r["warm_control_us"]),
            warm_active_us=num(
                r["warm_candidate_us" if selected else "warm_control_us"]
            ),
            rotate_control_us=num(r["rotation_stock_us"])
            if checkpoint
            else cold
            if layers > 1
            else None,
            rotate_active_us=num(r["rotation_candidate_us"])
            if checkpoint
            else num(r["dispatch_us"])
            if layers > 1
            else None,
            rotations=int(checkpoint) if checkpoint else layers if layers > 1 else None,
            prior_us=num(r.get("prior_us")),
            rel_l2_fp32=num(r.get("rel_l2_fp32")),
            rel_l2_stock=num(r["rel_l2_stock"]),
            runs=r["run1"]
            + "+"
            + r["run2"]
            + ("+" + r["rotation_tag"] if checkpoint else ""),
            gpus=1 if arch == "1151" else 2,
        ),
    )


def saved(ref, active):
    if ref is None or active is None:
        return None
    assert min(ref, active) > 0
    return 100 * (1 - active / ref)


def evidence(arch, *, strict=True):
    paths = [
        labs[arch],
        *(f"lab{arch}/runs/{subdir}/results.csv" for subdir in heads.values()),
    ]
    if any(
        (root / ("lab" + arch) / "rdna_linear" / (k + "_routes.json")).is_file()
        for k in heads
    ):
        paths.append(f"lab{arch}/runs/captured_heads/results.csv")
    for path in paths:
        if not (root / path).is_file() and (path != paths[0] or not strict):
            continue
        with (root / path).open() as f:
            for row in csv.DictReader(f):
                yield path, row


def gather(arch, strict=True):
    tables = live(arch)
    records = {}
    seen = set()
    for proof, r in evidence(arch, strict=strict):
        k = r["key"]
        mode = r["mode"]
        src, selected, cfg, details = extract(arch, r)
        signature = (src, mode, k)
        assert signature not in seen, signature
        seen.add(signature)
        if not selected:
            continue
        spec = tables.get(signature)
        # Even an interim workbook must not attach stale timings to a new kernel.
        if spec is None or json.loads(cfg) != spec:
            if strict:
                raise AssertionError((arch, signature, cfg, spec))
            continue
        sid = int(r["id"])
        target = shapes[sid]
        m, n, w, s = (int(r[n]) for n in ("m", "n", "k", "stride"))
        assert k == f"gfx{arch}/{m}/{n}/{w}/{s}", k
        assert (n, w) == (int(target["n"]), int(target["k"]))
        ctrl = details["control_us"]
        active = details["active_us"]
        # Capped heads remeasure the fused candidate in a separate comparison
        # with the plain FP32 path. Keep the numerator paired with its control.
        prior_candidate = num(r.get("prior_candidate_us"))
        if strict:
            assert ctrl and active and active < ctrl, (signature, ctrl, active)
            if src in heads:
                folder = "captured_heads" if mode == "graph" else heads[src]
                assert proof == f"lab{arch}/runs/{folder}/results.csv"
                assert sid in (127, 128, 142, 143) and mode in ("eager", "graph")
                if mode == "graph":
                    assert (
                        r["clock"] == "hip_event_per_replay" and int(r["rounds"]) >= 24
                    )
                assert r["output_dtype"] == "float32" and num(r["soft_cap"]) == 30
                assert spec["kernel"].startswith(
                    "capped_" if src == "capped" else "head_"
                )
            if src == "capped":
                prior = tables.get(("logits", mode, k))
                assert r["prior_kernel"] == (prior["kernel"] if prior else "stock"), (
                    signature
                )
                assert (
                    prior_candidate
                    and details["prior_us"]
                    and 0 < prior_candidate < details["prior_us"]
                ), signature
        if ctrl is None or active is None:
            continue
        model = target["source"]
        if sid in (127, 128, 142, 143):
            if src == "capped":
                model += " | rank-local FP32 with fused soft cap 30"
            elif src == "logits":
                model += " | FP32 with separate soft cap"
            elif src == "vllm":
                model += " | only with a BF16-output head"
            elif src == "functional":
                model += " | direct BF16 base logits"
        row = dict(
            arch="gfx" + arch,
            id=sid,
            kind=target["kind"],
            source=src,
            mode=mode,
            m=m,
            n=n,
            k=w,
            stride=s,
            kernel=spec["kernel"],
            control_us=ctrl,
            active_us=active,
            saved_pct=saved(ctrl, active),
            warm_control_us=details["warm_control_us"],
            warm_active_us=details["warm_active_us"],
            warm_saved_pct=saved(details["warm_control_us"], details["warm_active_us"]),
            rotations=details["rotations"],
            rotate_control_us=details["rotate_control_us"],
            rotate_active_us=details["rotate_active_us"],
            rotate_saved_pct=saved(
                details["rotate_control_us"], details["rotate_active_us"]
            ),
            prior_us=details["prior_us"],
            prior_kernel=r.get("prior_kernel"),
            prior_candidate_us=prior_candidate,
            vs_prior_pct=saved(
                details["prior_us"],
                prior_candidate if prior_candidate is not None else active,
            ),
            weight_gbs=2 * n * w / active / 1e3,
            logical_tflops=2 * n * w * m / active / 1e6,
            gpus=details["gpus"],
            rounds=r["rounds"],
            rel_l2_stock=details["rel_l2_stock"],
            rel_l2_fp32=details["rel_l2_fp32"],
            output_dtype="float32" if src in heads else "bfloat16",
            error_basis=r.get("error_basis") or "matched control",
            model=model,
            key=k,
            config=json.dumps(spec, sort_keys=True, separators=(",", ":")),
            runs=details["runs"],
            evidence=proof,
        )
        records[signature] = {
            key: round(value, 7)
            if isinstance(value, float) and not key.startswith("rel_l2")
            else value
            for key, value in row.items()
        }
    if strict:
        missing = set(tables) - set(records)
        assert not missing, (arch, len(missing), sorted(missing)[:3])
    return sorted(
        records.values(),
        key=lambda r: (r["id"], r["source"], r["stride"], r["mode"], r["m"]),
    )


def export(out, arches, strict=True):
    allrows = []
    roofs = average()
    for arch in arches:
        rows = gather(arch, strict)
        for row in rows:
            row.update(reference(row, roofs[row["arch"]]))
        allrows.extend(rows)
        print(
            arch,
            len(rows),
            len(live(arch)),
            Counter((r["source"], r["mode"]) for r in rows),
        )
    if out is not None:
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0]))
            w.writeheader()
            w.writerows(allrows)
    return allrows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arches", nargs="+", choices=list(labs), default=list(labs))
    p.add_argument("--interim", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    export(a.out, a.arches, not a.interim)
