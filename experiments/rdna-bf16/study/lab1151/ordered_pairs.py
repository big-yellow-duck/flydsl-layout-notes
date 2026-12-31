"""Measure the paired GDN and QSA schedules using vLLM's BF16 reduction order."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
R = HERE / "runs"
FAMILIES = {"gdn": [(12288, 64), (6144, 32)], "qsa": [(9216, 640), (4608, 640)]}


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def variants(m, aux):
    from lab1100.rdna_linear.row_dot import RowDotConfig

    choices = {}

    def add(j, u, cache, hot, store, order):
        cfg = RowDotConfig(
            lanes=32,
            cols=j,
            unroll=u,
            waves=1,
            chains=1,
            cache=cache,
            hot=hot,
            reduction=4,
            store_cache=store,
        )
        spec = dict(config=dict(kernel="row_dot", **asdict(cfg)), order=order)
        choices[json.dumps(spec, sort_keys=True)] = spec

    for j, c, h in product((1, 2), (0, 6), (0, 1)):
        add(j, 8, c, h, 0, 0)
    for u in (1, 2, 4):
        add(1, u, 6, 0, 0, 1)
        add(2, u, 0, 1, 3, 0)
    rng = Random(202413 + m * 231 + aux)
    while len(choices) < 32:
        j = rng.choice((1, 1, 2, 4))
        if m * j > 12:
            continue
        add(
            j,
            rng.choice((2, 4, 8, 8)),
            rng.choice((0, 1, 3, 6)),
            rng.randrange(2),
            rng.choice((0, 0, 3)),
            rng.choice([0, 1, 3, 4] if aux == 640 else [0, 1, 2]),
        )
    return list(choices.values())


def inspect(args):
    import flydsl.expr as fx
    import torch
    from lab1100.rdna_linear.paired import prepare
    from lab1151.isa import inspect_code

    choices = variants
    groups = FAMILIES
    if args.hybrid:
        from hybrid_grid import variants as choices
        from lab1151.rdna_linear.hybrid_pair import prepare

        groups = {k: v[:1] for k, v in FAMILIES.items()}
        assert all(2 <= m <= 5 for m in args.ms)
    dest = R / args.dir
    dest.mkdir(exist_ok=True)
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        for name, matrices in groups.items():
            plan = {}
            with (dest / f"{name}.isa.jsonl").open("x") as out:
                for m, (n, b) in product(args.ms, matrices):
                    shape = (m, n, b, 2048, 2112, 2112)
                    key = "gfx1151/" + "/".join(map(str, shape))
                    ts = [
                        torch.empty(s, dtype=torch.bfloat16)
                        for s in ((m, 2048), (n, 2112), (m, n), (b, 2112), (m, b))
                    ]
                    ts[1], ts[3] = ts[1][:, :2048], ts[3][:, :2048]
                    seen = set()
                    candidates = []
                    for spec in choices(m, b):
                        obj = prepare(shape, spec).compile(
                            ts, fx.Stream(None), compile_only=True
                        )
                        stats = inspect_code(obj)
                        assert stats["dot"] and stats["wavefront_size"] == 32
                        assert not args.hybrid or stats["wmma"]
                        spill = any(
                            stats[k]
                            for k in (
                                "scratch",
                                "private_segment_fixed_size",
                                "vgpr_spill_count",
                                "sgpr_spill_count",
                            )
                        )
                        keep = not spill and stats["digest"] not in seen
                        print(
                            json.dumps(dict(key=key, spec=spec, keep=keep, **stats)),
                            file=out,
                            flush=True,
                        )
                        if keep:
                            candidates.append(spec)
                            seen.add(stats["digest"])
                    assert candidates
                    print(name, m, n, len(candidates), flush=True)
                    plan[key] = candidates
            save(dest / f"{name}.json", plan)


def freeze(name, folder):
    dest = R / folder
    plans = json.loads((dest / f"{name}.json").read_bytes())
    scores = defaultdict(dict)
    for stage in ("layers", "single"):
        visited = defaultdict(list)
        for r in map(
            json.loads, (dest / f"{name}_{stage}.jsonl").read_text().splitlines()
        ):
            key = r["key"]
            visited[key].extend(r["specs"])
            assert r["aa"] and r["errors"][1][:2] == [0, 0]
            for i, spec in enumerate(r["specs"], 3):
                exact = r["errors"][i][:2] == [0, 0]
                code = json.dumps(spec, sort_keys=True)
                if code not in scores[key]:
                    scores[key][code] = []
                for mode in ("rotate",) if stage == "layers" else ("warm", "read"):
                    times = [median(v) for v in r[mode]]
                    scores[key][code].append(
                        1 - times[i] / min(times[:3]) if exact else -100
                    )
        assert dict(visited) == plans
    frozen = {}
    for key, rows in sorted(scores.items()):
        best = max(rows, key=lambda s: min(rows[s]))
        assert len(rows[best]) == 3
        print(
            key,
            len([v for v in rows.values() if min(v) > -100]),
            *[round(v * 100, 2) for v in rows[best]],
        )
        if min(rows[best]) > -100:
            frozen[key] = [json.loads(best)]
    save(dest / f"{name}_ordered.json", frozen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "freeze"))
    p.add_argument("--ms", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--dir", default="order_pairs")
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--family", choices=tuple(FAMILIES))
    a = p.parse_args()
    if a.action == "inspect":
        inspect(a)
    else:
        freeze(a.family, a.dir)
