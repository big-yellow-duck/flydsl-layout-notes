"""Sweep B-load cache policy at the winning M256 phase and transfer to M512."""

import os
import sys
from dataclasses import asdict

from .grid import records, route, save
from .phase import BASE, KEY, read


def build():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    from . import isa, strip_down

    control = read(str(BASE / "phase_hold"))[KEY]["candidate"]
    rows, plans = [], {}
    for m in (256, 512):
        kept = []
        seen = set()
        for bm, bn, bk, w in [(32, 64, 256, 4), (64, 32, 256, 4), (32, 32, 128, 2)]:
            for cache in range(7):
                cfg = strip_down.Config(bm, bn, bk, w, 1, 0, cache)
                spec = dict(kernel="strip_down", **asdict(cfg))
                info = isa.inspect(m, strip_down, cfg)
                rows.append(dict(m=m, **spec, **info))
                if not info["spills"] and info["digest"] not in seen:
                    kept.append(spec)
                    seen.add(info["digest"])
        assert kept[0] == control
        plans[route(m)] = kept
        print(m, len(kept), "distinct spill-free schedules")
    records("cache_probe_isa", rows)
    save("cache_probe_grid", plans)


def guard():
    import torch

    from .guard import check

    torch.manual_seed(470173)
    rows = []
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for key, specs in read("cache_probe_grid").items():
            m = int(key.split("/")[1])
            a = torch.empty((m, 8192), device="cuda", dtype=torch.bfloat16)
            raw = a.new_full((272, 8256), float("nan"))
            for spec in specs:
                errors = check(spec, a, raw[:, :8192], True)
                assert torch.isnan(raw[:, 8192:]).all()
                rows.append(dict(m=m, **spec, max_error=max(errors)))
    records("cache_probe_guard", rows)
    print(len(rows), "guards", max(r["max_error"] for r in rows))


if __name__ == "__main__":
    {"build": build, "guard": guard}[sys.argv[1]]()
