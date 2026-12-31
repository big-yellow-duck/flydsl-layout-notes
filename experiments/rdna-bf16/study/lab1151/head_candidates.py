"""Transfer packed-wave candidates to held-out eager logits tests on real head widths."""

import json
from plans import rows, runs, dump
from prepare import dims, indices, shapes


def build():
    best = {}
    for r in rows(["packs"]):
        if r["id"] not in (4, 5, 128):
            continue
        best[r["id"], r["m"]] = min(r["results"][2:], key=lambda v: v["us"])["spec"]
    out = {}
    for sid in (4, 5, 128, 127, 143, 142, 0, 1, 6, 8):
        n, k = (int(shapes[sid][d]) for d in ("n", "k"))
        for m in range(1, 9):
            nearest = min((1, 2, 4, 8), key=lambda v: (abs(v - m), -v))
            if k in (2048, 2304):
                like = 128 if k == 2304 else 4
                c = best.get((sid, nearest), best[like, nearest]).copy()
                if c["kernel"] == "split_dot":
                    c["rows"] = m
            else:
                w = 9 if k == 4608 else 8
                c = dict(
                    kernel="packed",
                    waves=w,
                    cols=2 if m <= 4 else 1,
                    cache=6,
                    chains=2,
                    fold=0,
                    rotate=0,
                    fixed_k=1,
                )
            for s in [k] if k % 1024 else [k + 64, k]:
                out[f"gfx1151/{m}/{n}/{k}/{s}"] = c
    dump("packs_head", out)
    dump(
        "packs_head_short",
        {
            k: v
            for k, v in out.items()
            if (
                dims(k)[0] in (1, 2, 4, 8) and indices[dims(k)[1:3]] in (4, 5, 128, 143)
            )
        },
    )
    return out


if __name__ == "__main__":
    build()
