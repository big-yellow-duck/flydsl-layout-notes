"""gfx1151 ordinary dot products preserving wvSplitK's per-lane order.

Restrict the native comparison to shapes covered by vLLM's ordinary 32 MiB
weight guard. Each configuration uses a single dot2 chain at fixed K order
and the 8,4,2,1,+16 reduction to lane 31. wvSplitK reads 16 elements per
thread at K >= 1024 on the APU and 8 elements below it. Compare outputs
directly before letting the ordinary confirmation campaign review timings.
"""

import argparse, csv, json, random
from collections import defaultdict
from pathlib import Path
from strip_try import save
from real_roles import roles

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
IDS = (24, 93, 109, 110, 111, 112, 114, 115, 116, 117, 118, 119, 120, 154, 155, 4, 5)


def grid(m, k):
    red = 4 if k >= 1024 else 3
    steps = k // 256
    assert k % 256 == 0 and (red == 3 or steps % 2 == 0)
    rng = random.Random(95493 + k * 29 + m)
    rows = {}

    def add(j, u, c, h, s):
        if steps % u or m * j > 16 or u * j * m > 128:
            return
        v = dict(
            kernel="row_dot",
            waves=1,
            lanes=32,
            cols=j,
            unroll=u,
            chains=1,
            cache=c,
            hot=h,
            reduction=red,
            rotate=0,
            store_cache=s,
        )
        rows[json.dumps(v, sort_keys=True)] = v

    for u in (min(steps, 8), min(steps, 4)):
        for j in (1, 2):
            for c in (0, 6):
                add(j, u, c, 0, 0)
                add(j, u, c, 1, 0)
    for _ in range(96):
        if len(rows) >= 24:
            break
        add(
            rng.choice([1, 2, 4]),
            min(steps, rng.choice([1, 2, 4, 8, 16])),
            rng.choice([0, 1, 3, 6]),
            rng.randint(0, 1),
            rng.choice([0, 3]),
        )
    return list(rows.values())


def plans():
    data = {}
    for s in csv.DictReader((ROOT.parent / "tuning_shapes.csv").open()):
        sid = int(s["id"])
        if sid not in IDS:
            continue
        n, k = int(s["n"]), int(s["k"])
        pitch = k + 64 if k % 1024 == 0 else k
        if sid in roles:
            assert roles[sid][:3] == (n, k, pitch)
        for m in range(1, 6):
            if m > 1 and n * k * 2 > 32 << 20:
                continue
            data[f"gfx1151/{m}/{n}/{k}/{pitch}"] = grid(m, k)
    save("canonical_raw", data)


def prune():
    choices = defaultdict(list)
    seen = set()
    for r in csv.DictReader((RUN / "isa_canonical.csv").open()):
        if any(
            int(r[name])
            for name in (
                "scratch",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        ):
            continue
        assert (
            int(r["dot"])
            and r["kernel"] == "row_dot"
            and int(r["wavefront_size"]) == 32
        )
        key = r["key"]
        signature = (key, r["digest"])
        if signature not in seen:
            seen.add(signature)
            choices[key].append(json.loads(r["spec"]))
    assert set(choices) == set(json.loads((RUN / "canonical_raw.json").read_bytes()))
    save("canonical_pool", choices)


def verify():
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from common import dispatch, layer, key
    from prepare import indices

    plans = json.loads((RUN / "canonical_pool.json").read_bytes())
    good = {}
    torch.manual_seed(419538)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        (RUN / "canonical_parity.jsonl").open("x") as fp,
    ):
        for route, choices in sorted(
            plans.items(), key=lambda kv: kv[0].split("/")[2:]
        ):
            _, m, n, k, _ = route.split("/")
            m, n, k = map(int, (m, n, k))
            w = layer(indices[n, k])
            assert key(m, w) == route
            x = torch.empty((m, k), device="cuda", dtype=w.dtype)
            control = dispatch("vllm")
            fns = [dispatch(c) for c in choices]
            wrong = [0] * len(fns)
            total = 0
            for scale in (1.0, 0.03, 4.0):
                x.normal_(std=scale)
                ref = control(x, w)
                for i, fn in enumerate(fns):
                    out = fn(x, w)
                    wrong[i] += int((out != ref).sum())
                total += ref.numel()
            valid = [cfg for cfg, miss in zip(choices, wrong) if not miss]
            print(
                json.dumps(
                    dict(key=route, specs=choices, different=wrong, per_spec=total)
                ),
                file=fp,
                flush=True,
            )
            print(route, len(valid), len(choices), max(wrong), flush=True)
            if valid:
                good[route] = valid
            del w
    save("canonical_grid", good)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plans", "prune", "verify", "ids"])
    opt = p.parse_args()
    if opt.stage == "ids":
        print(",".join(map(str, IDS)))
    else:
        dict(plans=plans, prune=prune, verify=verify)[opt.stage]()
