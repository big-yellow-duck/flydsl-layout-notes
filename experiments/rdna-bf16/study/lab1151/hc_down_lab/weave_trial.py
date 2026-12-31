"""Build, guard and measure private K16 layouts against the held runtime strip."""

import argparse
import os
from dataclasses import asdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import anchor
from .grid import ROOT, read, records, save
from .phase import BASE, KEY


def build():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    from . import isa, weave

    control = read(str(BASE / "phase_hold_winners"))[KEY]
    plans = [control]
    seen = set()
    rows = []
    for contiguous in (1, 0):
        for shift in range(32):
            tails = (1, 0, 2, 4, 8, 16, 31) if shift in (1, 31) else (1,)
            for tail in tails:
                cfg = weave.Config(shift, tail, contiguous)
                spec = dict(kernel="weave", **asdict(cfg))
                info = isa.inspect(256, weave, cfg)
                rows.append({**spec, **info})
                if not info["spills"] and info["digest"] not in seen:
                    plans.append(spec)
                    seen.add(info["digest"])
    records("weave_isa", rows)
    save("weave_grid", {KEY: plans})
    print(len(rows), "compiled", len(seen), "unique spill-free layouts")


def run(index):
    import torch

    from rdna_linear import ops

    from . import controlled, weave

    base = ops.resolve

    def resolve(spec):
        if spec["kernel"] != "weave":
            return base(spec)
        return weave.matmul, weave.Config(
            **{k: v for k, v in spec.items() if k != "kernel"}
        )

    paths = [
        Path(__file__),
        Path(weave.__file__),
        ROOT.parents[1] / "lab1201/rdna_linear/local_k.py",
    ]
    hashes = {str(p): controlled.sha(p) for p in paths}
    if index == 0:
        plans = read("weave_grid")[KEY]
        fn, cfg = resolve(plans[0])
        torch.manual_seed(932827)
        rows = []
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            a = torch.empty((256, 8192), device="cuda", dtype=torch.bfloat16)
            raw = a.new_full((272, 8256), float("nan"))
            b = raw[:, :8192]
            for spec in plans[1:]:
                op, c = resolve(spec)
                a.normal_()
                b.normal_()
                op(a, b, c)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    y = op(a, b, c)
                worst = 0
                for _ in range(2):
                    a.normal_()
                    b.normal_()
                    y.fill_(float("nan"))
                    graph.replay()
                    copy = y.clone()
                    y.fill_(float("nan"))
                    graph.replay()
                    assert torch.equal(copy.view(torch.int16), y.view(torch.int16))
                    assert torch.isnan(raw[:, 8192:]).all()
                    origin = fn(a, b, cfg)
                    if c.contiguous and c.shift == 1:
                        assert torch.equal(
                            origin[:, :256].view(torch.int16),
                            y[:, :256].view(torch.int16),
                        )
                    if c.contiguous and c.tail_shift == 1:
                        assert torch.equal(
                            origin[:, 256:].view(torch.int16),
                            y[:, 256:].view(torch.int16),
                        )
                    ref = a.float() @ b.float().T
                    for sl in (slice(None, 256), slice(256, 260), slice(260, None)):
                        err = float(
                            (y[:, sl].float() - ref[:, sl]).norm() / ref[:, sl].norm()
                        )
                        assert 0 <= err < 0.003
                        worst = max(worst, err)
                rows.append(dict(**spec, max_error=worst))
        records("weave_guard", rows)
        print(
            "guarded",
            len(rows),
            "max relative error",
            max(r["max_error"] for r in rows),
        )
    tag = ("weave", "weave_hold0", "weave_hold1")[index]
    args = argparse.Namespace(
        tag=tag,
        plan=str(ROOT / "weave_grid") if not index else "weave_hold",
        hold=bool(index),
        reverse=index == 2,
        profile=False,
        seed=(456871, 544237, 751943)[index],
    )
    with patch.object(ops, "resolve", resolve):
        anchor.run(args)
    assert hashes == {str(p): controlled.sha(p) for p in paths}
    anchor.write(tag + ".private", hashes)


def freeze():
    from .qualify import checked, comparison, digest

    r = checked("weave", ROOT / "weave_grid.json")[KEY]
    assert all(
        digest(Path(p)) == v for p, v in read(str(BASE / "weave.private")).items()
    )
    times = r["times"]["rotate"]
    gain, i = max((comparison(r, "rotate", i, 2)[0], i) for i in range(3, len(times)))
    print(
        "stock,control,best us",
        *[round(median(times[j]), 3) for j in (0, 2, i)],
        "saving %",
        round(gain * 100, 2),
        r["specs"][i],
    )
    if gain >= 0.02:
        anchor.write(
            "weave_hold", {KEY: {"current": r["specs"][2], "candidate": r["specs"][i]}}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["build", "screen", "freeze", "forward", "reverse"]
    )
    action = p.parse_args().action
    if action in ("build", "freeze"):
        {"build": build, "freeze": freeze}[action]()
    else:
        run(["screen", "forward", "reverse"].index(action))
