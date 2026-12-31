"""Select HC schedules using hot, evicted and different-layer graph costs together.

No timings from this stage qualify a route. A fresh holdout includes every
layer and uses independent operands, duplicate stock controls and balanced order.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from .plans import parse, route_key
from .review import packed, rank, save, score


def prepare(paths, rematch, base):
    primary = rank(paths)
    repeat = json.loads(rematch.read_bytes())
    previous = json.loads(base.read_bytes())
    out = {}
    arch = parse(next(iter(previous)))[0]
    if arch != "gfx1100":
        # Each row count has its own dot validity conditions. Only transfer
        # WMMA schedules, and recheck M grouping on the receiving shape.
        for key, nominee in previous.items():
            _, m, pitch = parse(key)
            if pitch != 272 or m > 512:
                continue
            options = [nominee, *repeat.get(key, [])]
            if m >= 16:
                for prev in (16, 24, 32, 40, 64, 128, 256, 512):
                    other = route_key(arch, prev, 272)
                    if prev * 4 < m or m * 4 < prev:
                        continue
                    for v in (previous[other], *[q for _, q in primary[other][:2]]):
                        if v["kernel"] in ("dot", "subwave") or math.ceil(
                            m / v["tile_m"]
                        ) % v.get("group_m", 1):
                            continue
                        options.append(v)
            options.extend(v for _, v in primary[key][:7])
            out[key] = list({packed(v): v for v in options}.values())
        return out
    for m in (16, 24, 40, 64):
        key = route_key("gfx1100", m, 272)
        items = list(repeat[key])
        for prev in (16, 24, 32, 40, 64):
            other = route_key("gfx1100", prev, 272)
            items.append(previous[other])
            items.extend(repeat[other][:3])
            items.extend(
                v
                for v in repeat[other]
                if v["kernel"] == "split" and v["silu"] and v["tile_m"] == 16
            )
        items.extend(v for _, v in primary[key][:12])
        valid = [
            v for v in items if math.ceil(m / v["tile_m"]) % v.get("group_m", 1) == 0
        ]
        out[key] = list({packed(v): v for v in valid}.values())
    return out


def screen(args):
    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from .bench import operands, isolated, fused, capture, check, trial, load_weights

    plan = json.loads(args.plan.read_bytes())
    controls = json.loads(args.routes.read_bytes())
    arch = torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0]
    keys = sorted(plan, key=parse, reverse=args.reverse)
    here = Path(__file__)
    h = hashlib.sha256()
    for p in (
        args.plan,
        args.routes,
        here,
        *(
            here.with_name(f + ".py")
            for f in ("bench", "split", "wmma", "dot", "subwave")
        ),
    ):
        h.update(p.read_bytes())
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        args.out.open("x") as f,
    ):
        assert not args.inputs or args.weights
        weights = load_weights(args.weights) if args.weights else None
        evict = torch.ones(64 << 20, device="cuda")
        for key in keys:
            target, m, pitch = parse(key)
            assert target == arch and pitch == 272
            prior = (
                None
                if arch == "gfx1151" and m in (1, 2, 4)
                else controls.get(f"{arch}/{m}/8192/256/256")
            )
            torch.manual_seed(args.seed + m)
            data = operands(m, pitch, 40, weights, args.inputs)
            for start in range(0, len(plan[key]), 12):
                specs = plan[key][start : start + 12]
                functions = [
                    isolated(arch, m, None),
                    isolated(arch, m, prior),
                    *(fused(s) for s in specs),
                ]
                scores = []
                evidence = []
                for length in (1, 40):
                    group = data[:length]
                    graphs = [capture(fn, group) for fn in functions]
                    errors = check(group, graphs, True, False)
                    metrics = trial(
                        graphs, 12, args.seed + m + start + length, evict, length
                    )
                    controls_record = dict(
                        errors=errors, aa=False, rounds=12, **metrics
                    )
                    scores.append(
                        [score(controls_record, i + 2) for i in range(len(specs))]
                    )
                    evidence.append(controls_record)
                    del graphs
                row = dict(
                    key=key,
                    chunk=start // 12,
                    source_sha=h.hexdigest(),
                    seed=args.seed,
                    reverse=args.reverse,
                    weights=bool(weights),
                    actual=bool(args.inputs),
                    independent=prior,
                    specs=specs,
                    timings=evidence,
                    scores=scores,
                )
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(
                    key, start, len(specs), round(max(scores[1]) * 100, 2), flush=True
                )


def choose(plan, baseline, results):
    trials = json.loads(plan.read_bytes())
    old = json.loads(baseline.read_bytes())
    scores = {key: {} for key in trials}
    orientations = set()
    seeds = set()
    for path in results:
        cases = {}
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            key = rec["key"]
            orientations.add(rec["reverse"])
            seeds.add(rec["seed"])
            for index, spec in enumerate(rec["specs"]):
                cases.setdefault(key, []).append(spec)
                points = [score(t, index + 2) for t in rec["timings"]]
                assert points == [q[index] for q in rec["scores"]]
                scores[key].setdefault(packed(spec), []).extend(points)
        assert cases == trials
    assert len(orientations) == len(seeds) == 2
    updates = {}
    for key, opts in scores.items():
        assert all(len(v) == 4 for v in opts.values())
        choice = max(opts, key=lambda k: min(opts[k]) + 0.05 * sum(opts[k]))
        updates[key] = json.loads(choice)
        print(key, [round(100 * v, 2) for v in opts[choice]], choice)
    return {**old, **updates}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "screen", "choose"))
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--routes", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--runs", type=Path, nargs="+")
    p.add_argument("--seed", type=int)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.action == "screen":
        screen(args)
    elif args.action == "prepare":
        plans = prepare(args.runs, args.plan, args.base)
        save(args.out, plans)
        print(len(plans), sum(map(len, plans.values())))
    else:
        save(args.out, choose(args.plan, args.base, args.runs))
