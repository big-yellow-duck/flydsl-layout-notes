"""Classify linear calls in the saved Qwen4 gfx1151 traces, without a GPU.

These invariants describe the norm_tree capture only. Treat differences as a
reason to inspect the trace before applying the attribution to another model.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

P0 = Path(__file__).resolve().parents[1] / "qwen4-rdna-p0"

# (input K, output N, calls per forward when unfused), TP1. The checkpoint
# inventory in weights.py checks the components before merging and padding.
QWEN = {
    "gdn_qkvz": (2048, 12288, 30),
    "qsa_qkv": (2048, 9216, 10),
    "attn_out": (4096, 2048, 40),
    "lm_head": (2048, 248320, 1),
    "hc_down_inject": (8192, 272, 80),
    "ple_kv": (2048, 10240, 1),
    "shared_gate_up": (2048, 1024, 40),
    "shared_down": (512, 2048, 40),
    "gdn_ba": (2048, 64, 30),
    "qsa_indexer": (2048, 640, 10),
    "hc_final_down": (8192, 256, 1),
    "hc_up": (256, 8192, 81),
    "router": (2048, 256, 40),
    "shared_scalar_gate": (2048, 1, 40),
}


def read_rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def windows(directory):
    markers = {
        r["Function"]: (int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
        for r in read_rows(directory / "model_marker_api_trace.csv")
        if r["Domain"] == "MARKER_CORE_RANGE_API"
    }
    groups = defaultdict(list)
    for r in read_rows(directory / "model_kernel_trace.csv"):
        t = int(r["Start_Timestamp"])
        for tag, (start, stop) in markers.items():
            if start <= t < stop:
                groups[tag].append(
                    (
                        int(r["Dispatch_Id"]),
                        r["Kernel_Name"],
                        int(r["Grid_Size_X"]),
                        r["Queue_Id"],
                    )
                )
                break
    assert groups.keys() == markers.keys()
    return {tag: sorted(rs) for tag, rs in groups.items()}


def classify(rows, m):
    """Identify GEMMs by surrounding operators, never by duration."""
    # In a full or segmented graph the router and experts can execute on
    # other queues, interleaved with the attention projection dispatches.
    (main,) = {r[3] for r in rows if "_hc_silu_" in r[1]}
    others = [r for r in rows if r[3] != main]
    side = {}
    for j, (idx, name, grid, _) in enumerate(others):
        if "Cijk" in name or "wvSplitK" in name:
            assert "vllm::moe::topk" in others[j + 1][1]
            assert "wvSplitK" in name or grid == 512
            side[idx] = ("router", "wvSplitK" if "wvSplitK" in name else "Cijk")
    assert len(side) in (0, 40)
    rows = [r for r in rows if r[3] == main]
    names = [x[1] for x in rows]

    def anchors(pattern, count):
        hits = [i for i, s in enumerate(names) if pattern in s]
        assert len(hits) == count, (pattern, len(hits), count)
        return hits

    gemms = {
        i for i, s in enumerate(names) if "wvSplitK" in s or s.startswith("Cijk_A")
    }
    post = {i for i, s in enumerate(names) if s.startswith("Cijk_SB")}
    assigned = {}

    def add(i, role):
        assert i in gemms and i not in assigned, (role, i, names[i][:64])
        assigned[i] = role

    fused = m <= 4
    mixers = anchors("_hc_silu_", 81)
    for j, i in enumerate(mixers):
        add(i - 1, "hc_down_inject" if j < 80 else "hc_final_down")
        assert ("_hc_silu_up_mix" in names[i]) == fused
        if not fused:
            add(i + 1, "hc_up")
    for left, right in zip(mixers[:-1:2], mixers[1::2], strict=True):
        qkv, middle, out = [
            i for i in range(left, right - 1) if i in gemms and i not in assigned
        ]
        if "_causal_conv1d" in names[middle + 1]:
            assert middle == qkv + 1 and "layer_norm_fwd" in names[out - 1]
            add(qkv, "gdn_qkvz")
            add(middle, "gdn_ba")
        else:
            assert "_gemma_rms_norm_kernel" in names[qkv + 3]
            assert any("_gemma_rms_norm_kernel" in n for n in names[middle + 1 : out])
            add(qkv, "qsa_qkv")
            add(middle, "qsa_indexer")
        add(out, "attn_out")
    for i in anchors("_ZN4vllm18act", 40):
        add(i - 1, "shared_gate_up")
        add(i + 1, "shared_down")
        add(i + 2, "shared_scalar_gate")
    for i in post:
        assert assigned[i - 1] == "shared_scalar_gate" and "PostGSU" in names[i]
    add(anchors("_ple_gate_kernel", 1)[0] - 1, "ple_kv")
    add(max(gemms), "lm_head")
    # Outside capture the router GEMM runs before the shared expert.
    if not side:
        for left, right in zip(mixers[1::2], mixers[2::2], strict=True):
            (router,) = [
                i for i in range(left, right - 1) if i in gemms and i not in assigned
            ]
            add(router, "router")
    expected = {
        key: shape[2] for key, shape in QWEN.items() if not (key == "hc_up" and fused)
    }
    if side:
        del expected["router"]
    assert Counter(assigned.values()) == expected and assigned.keys() == gemms
    assert len(gemms | post) == sum("Cijk" in s or "wvSplit" in s for s in names)
    if m in (2, 4, 8):
        for i, role in assigned.items():
            if names[i].startswith("Cijk_Alik"):
                assert rows[i][2] == 2 * QWEN[role][1], (i, role, rows[i][2])
    return (
        side
        | {
            rows[i][0]: (role, "wvSplitK" if "wvSplitK" in names[i] else "Cijk")
            for i, role in assigned.items()
        }
        | {rows[i][0]: ("shared_scalar_gate", "PostGSU") for i in post}
    )


def parse(trace, steps, m):
    width, rem = divmod(len(trace), steps)
    assert not rem
    labels = {}
    for i in range(0, len(trace), width):
        step = trace[i : i + width]
        assert [g for _, name, g, _ in step if "_ple_gate_kernel" in name] == [128 * m]
        labels.update(classify(step, m))
    return labels


def extract():
    directory = P0 / "norm_oct_pmc"
    summary = json.loads((directory / "summary.json").read_text())
    membership = json.loads((P0 / "api_norm/graph_membership.json").read_text())
    values = defaultdict(dict)
    for r in read_rows(directory / "model_counter_collection.csv"):
        key = r["Counter_Name"]
        if key in ("GRBM_COUNT", "FETCH_SIZE"):
            entry = values[int(r["Dispatch_Id"])]
            assert key not in entry
            entry[key] = float(r["Counter_Value"])
    observed = windows(directory)
    control = windows(P0 / "api_norm")
    assert observed.keys() == control.keys() == summary.keys()
    result = []
    for tag, rows in observed.items():
        phase, bs, seq = re.fullmatch(r"(decode|prefill)_b(\d+)_n(\d+)", tag).groups()
        steps = summary[tag]["steps"]
        valid = summary[tag]["counters_valid"]
        m = int(bs) * (int(seq) if phase == "prefill" else 1)
        if m == 8192:
            # First marked iteration of the chunked prefill only.
            m = 6336
        if phase == "decode":
            info = membership[tag]
            assert info["api_launches"] == steps
            assert (
                sum(
                    v
                    for k, v in info["outside_names"].items()
                    if "wvSplitK" in k or "Cijk" in k
                )
                == 1
            )

        labels = parse(rows, steps, m)
        assert Counter(labels.values()) == Counter(
            parse(control[tag], steps, m).values()
        ), tag
        if valid:
            assert all(
                values[i]["GRBM_COUNT"] > 0 and values[i]["FETCH_SIZE"] >= 0
                for i, _, _, _ in rows
            )
        totals = (
            {
                key: sum(values[i][key] for i, _, _, _ in rows)
                for key in ("GRBM_COUNT", "FETCH_SIZE")
            }
            if valid
            else {}
        )
        for role, (k, n, _) in QWEN.items():
            ids = [i for i, (label, _) in labels.items() if label == role]
            if not ids:
                continue
            routes = Counter(labels[i][1] for i in ids)

            shares = {
                key: round(100 * sum(values[i][key] for i in ids) / total, 4)
                for key, total in totals.items()
            }
            assert all(count % steps == 0 for count in routes.values())
            calls = len(ids) - routes["PostGSU"]
            assert calls % steps == 0
            result.append(
                dict(
                    marker=tag,
                    steps=steps,
                    m=int(bs) if role == "lm_head" else m,
                    k=k,
                    n=n,
                    role=role,
                    calls_per_step=calls // steps,
                    wvSplitK_per_step=routes["wvSplitK"] // steps,
                    Cijk_per_step=routes["Cijk"] // steps,
                    PostGSU_per_step=routes["PostGSU"] // steps,
                    counters_valid=valid,
                    grbm_share_pct=shares.get("GRBM_COUNT", ""),
                    fetch_share_pct=shares.get("FETCH_SIZE", ""),
                )
            )
    return result
