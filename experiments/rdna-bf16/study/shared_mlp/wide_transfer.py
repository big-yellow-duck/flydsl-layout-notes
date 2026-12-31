"""Transfer the best two-device schedules to adjacent batch and prefill widths."""

from argparse import ArgumentParser
from dataclasses import asdict
from math import log2
from pathlib import Path
import json

from hc_gated.review import packed, save
from .wide_search import ranking, MS


def candidates(arch, tp, inputs, prior, targets):
    from .wide import Matrix, parameters
    from .wide_grid import pilot

    plan = json.loads((inputs / f"screen{tp}.json").read_bytes())
    folder = prior / f"tp{tp}" / "screen"
    scores = ranking(plan, [folder / f"screen{i}.jsonl" for i in (0, 1)], tp)
    winners = json.loads((folder / "hold.json").read_bytes())
    ms = {int(k.split("/")[1]) for k in plan}
    mid = 512 // tp
    result = {}
    for m in targets:
        assert m in MS and m not in ms
        nearest = sorted(ms, key=lambda t: (abs(log2(t / m)), t))[:3]
        for stage in ("up", "down"):
            up = stage == "up"
            choices = []
            for n in nearest:
                top = winners[f"{arch}/{n}/shared"][0][stage]
                if top:
                    choices.append(top)
                choices.extend(s for _, s in scores[f"{arch}/{n}/{stage}"][:5])
            if m >= 1024:
                # Prefer one wave per output tile when M alone keeps all
                # SIMDs busy. Keep both projection shapes and both B layouts.
                for bm, bn in [(64, 32), (32, 32), (32, 64), (64, 16), (16, 32)]:
                    for order in (0, 2):
                        for u in (2, 4):
                            choices.append(
                                asdict(
                                    Matrix(
                                        bm=bm,
                                        bn=bn,
                                        waves_k=1,
                                        unroll=u,
                                        cache=0 if u == 2 else 6,
                                        order=order,
                                        gate_rows=4 if up else 1,
                                        rotate=1,
                                    )
                                )
                            )
            else:
                choices.extend(asdict(c) for c in pilot(m, up, mid))
            selected = {}
            for cfg in choices:
                parameters(m, up, Matrix(**cfg), mid)
                selected[packed(cfg)] = cfg
            result[f"{arch}/{m}/{stage}"] = list(selected.values())
    return result


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("arch")
    ap.add_argument("tp", type=int, choices=(1, 2))
    ap.add_argument("--ms", type=int, nargs="+", default=[40, 56, 1024, 1856, 2048])
    ap.add_argument("--name", default="transfer")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    inputs = root / "lab1151/runs/wide" / a.arch
    prior = root / ("lab" + a.arch[3:]) / "runs/shared_wmma"
    result = candidates(a.arch, a.tp, inputs, prior, a.ms)
    save(inputs / f"{a.name}{a.tp}.raw.json", result)
    print(
        a.arch,
        a.tp,
        len(result),
        "projections",
        sum(map(len, result.values())),
        "schedules",
    )
