"""Check scratch-free replacements at the short K of the Inkling 2 Mini head."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
R = ROOT / "runs"
MODES = {"capped": "capped_wmma", "logits": "head_wmma", "original": "pipeline"}


def save(name, data):
    (R / (name + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(name, len(data), sum(map(len, data.values())))


def load(name):
    return json.loads((R / (name + ".json")).read_bytes())


def keys():
    for m in (32, 64):
        yield f"gfx1151/{m}/100512/2304/2304", m


def packed(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


def params(m):
    # K=2304 has nine 256-element strips. Single-buffer LDS can
    # accommodate a full strip. A two-stage schedule needs K <= 128.
    rng = random.Random(8329 + m)
    for bn in (16, 32, 64, 128):
        for wm, wn in ((1, 1), (2, 1), (1, 2), (2, 2), (1, 4), (2, 4), (4, 2), (4, 1)):
            if m % (16 * wm) or bn % (16 * wn):
                continue
            for bk, st in [(256, 1), (128, 2), (128, 1), (64, 2)]:
                rows = 256 * wm * wn // bk
                if m % rows or bn % rows or m * bn // (32 * wm * wn) > 80:
                    continue
                for i in range(13 if bn <= 64 else 6):
                    direct = int(i >= 10 or i == 5)
                    if (8 if direct else m * bk * st) + bn * bk * st > 32768:
                        continue
                    order = i % 3 if i < 6 else rng.choice([0, 0, 1, 1, 2, 3, 4])
                    spec = dict(
                        kernel="capped_wmma",
                        group_m=2,
                        group_tile_m=m,
                        group_tile_n=bn,
                        waves_m=wm,
                        waves_n=wn,
                        stage_k=bk,
                        stages=st,
                        right_cache_modifier=6 if i < 8 else rng.choice([0, 1, 3, 6]),
                        store_cache=3 if i < 6 else rng.choice([0, 1, 3, 6]),
                        pad=-1,
                        schedule=order,
                        rotate=(
                            1
                            if i < 3
                            else (0 if i < 6 else rng.choice([0, 1, 2, 3, 5, 7]))
                        ),
                        specialize=(2 if i < 6 else rng.choice([0, 1, 2])),
                        direct=direct,
                    )
                    yield spec


def create():
    jobs = {}
    for key, m in keys():
        catalog = {packed(v): v for v in params(m)}
        for row in map(json.loads, (R / "head_scan.jsonl").read_text().splitlines()):
            if row["key"] != key:
                continue
            for s in sorted(row["options"][1:], key=lambda x: x["median"])[:8]:
                v = s["spec"]
                catalog[packed(v)] = v
        jobs[key] = list(catalog.values())
    save("pres_raw", jobs)


def prune(source, dest):
    raw = load(source)
    jobs = {k: [] for k in raw}
    seen = set()
    rejects = Counter()
    used = set()
    with (R / ("isa_" + source + ".csv")).open() as f:
        for row in csv.DictReader(f):
            key = row["key"]
            spec = json.loads(row["spec"])
            assert int(row["part"]) == 0 and int(row["wavefront_size"]) == 32
            assert int(row["wmma"]) > 0 and spec in raw[key]
            used.add((key, packed(spec)))
            pair = (key, row["digest"])
            if any(
                int(row[n])
                for n in (
                    "private_segment_fixed_size",
                    "scratch",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                )
            ):
                rejects["scratch"] += 1
            elif pair in seen:
                rejects["duplicate"] += 1
            else:
                seen.add(pair)
                jobs[key].append(spec)
    assert {(key, packed(v)) for key, opts in raw.items() for v in opts} == used
    assert all(jobs.values())
    print(rejects)
    save(dest, jobs)


def nominees():
    jobs = {}
    rows = [json.loads(s) for s in (R / "pres_scan.jsonl").read_text().splitlines()]
    assert {r["key"] for r in rows} == set(load("pres_grid"))
    for row in rows:
        opts = row["options"]
        ranking = sorted(opts[1:], key=lambda v: median(v["us"]))
        assert len(ranking) >= 12
        for n in (100512, 201024):
            key = row["key"].replace("/100512/", f"/{n}/")
            jobs[key] = []
            for kernel in MODES.values():
                if kernel == "pipeline" and key != "gfx1151/32/201024/2304/2304":
                    continue
                for v in ranking[:12]:
                    jobs[key].append(dict(v["spec"], kernel=kernel))
    save("pres_short", jobs)


def race(args):
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from fp32_head.bench import sample, prepare
    from fp32_head.search import SIZES
    from fp32_head import softcap, ops
    from lab1151.rdna_linear import ops as bf16

    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    jobs = load("pres_finalists")
    rng = random.Random(args.seed)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        (R / (args.tag + ".jsonl")).open("x") as f,
    ):
        for sid in sorted([127, 128], reverse=args.reverse):
            n, k = SIZES[sid]
            head, _, _ = prepare(sid, args.seed)
            w = head.weight
            columns = torch.arange(193, device="cuda").mul_(20317).remainder_(n)
            for m in sorted([32, 64], reverse=args.reverse):
                key = f"gfx1151/{m}/{n}/{k}/{k}"
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                for mode, kernel in MODES.items():
                    bucket = [v for v in jobs[key] if v["kernel"] == kernel]
                    if not bucket:
                        continue
                    name = mode + "_eager_routes" if mode != "original" else "routes"
                    old = load("isa_base/" + name)[key]
                    op = {"original": bf16, "logits": ops, "capped": softcap}[mode]
                    # Timed rounds refresh x in place. Each output mode needs
                    # a new reference for its own first input.
                    fp = x.float() @ w.index_select(0, columns).float().T
                    ref = 30 * torch.tanh(fp / 30) if mode == "capped" else fp
                    data = []
                    funcs = []
                    for candidate in [old] + [v for v in bucket if v != old]:
                        fn, conf = op.resolve(candidate)

                        def call(fn=fn, conf=conf):
                            return fn(x, w, conf)

                        y = call()
                        err = float(
                            (y.index_select(1, columns).float() - ref).norm()
                            / ref.norm()
                        )
                        assert err < (0.003 if mode == "original" else 2e-5), (
                            mode,
                            key,
                            candidate,
                            err,
                        )
                        del y
                        data.append(dict(spec=candidate, error=err, times=[]))
                        funcs.append(call)
                    indices = list(range(len(data)))
                    for i in range(12):
                        if i % 2 == 0:
                            rng.shuffle(indices)
                        else:
                            indices.reverse()
                        x.normal_()
                        for j in indices:
                            data[j]["times"].append(sample(funcs[j]))
                    best = (
                        min(range(1, len(data)), key=lambda j: median(data[j]["times"]))
                        if len(data) > 1
                        else 0
                    )
                    summary = dict(
                        mode=mode,
                        key=key,
                        seed=args.seed,
                        reverse=args.reverse,
                        options=data,
                        best=best,
                    )
                    print(json.dumps(summary, allow_nan=False), file=f, flush=True)
                    prior = median(data[0]["times"])
                    current = median(data[best]["times"])
                    print(
                        mode,
                        key,
                        round(prior, 1),
                        round(current, 1),
                        round(100 * (1 - current / prior), 2),
                        flush=True,
                    )
            del head, w


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=("create", "prune", "screen", "short", "clean", "race")
    )
    ap.add_argument("--tag")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    if args.action == "create":
        create()
    elif args.action == "prune":
        prune("pres_raw", "pres_grid")
    elif args.action == "screen":
        from head_search import screen
        import torch
        from vllm.config import VllmConfig, set_current_vllm_config

        with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
            screen("pres_scan", load("pres_grid"), 6, 516329, False)
    elif args.action == "short":
        nominees()
    elif args.action == "clean":
        prune("pres_short", "pres_finalists")
    else:
        race(args)
