"""Carry the layout hypotheses to long prefill and padded dense weights."""

from .targets import case_key, controls, write


def plan(sid, m):
    key = case_key(f"{sid}/{m}")
    specs = controls(key)
    base = specs[0]

    def add(cfg, width, **override):
        c = cfg | {"kernel": "epilogue", "width": width} | override
        if m % c["group_tile_m"]:
            return
        if width > 10 and c["group_tile_n"] % (16 * c["waves_n"] * (width % 10)):
            return
        if width >= 50 and c["stages"] != 1:
            return
        if c not in specs:
            specs.append(c)

    for w in (2, 22, 24, 44, 54):
        add(base, w, exchange=2 if w % 10 > 2 else 0)
    # The top M8192 direct layouts used static pitches and one M group,
    # with the B permutation applied in global memory or at LDS publication.
    origin = controls(case_key("111/8192"))[0] | {"group_m": 1, "specialize": 2}
    add(origin, 54)
    add(origin, 44)
    if sid in (111, 112):
        for gm in (2, 4):
            add(origin, 54, group_m=gm)
        add(origin, 54, store_cache=0)
        add(origin, 44, store_cache=0)
        if sid == 111 and m in (512, 8192):
            for w in (44, 54):
                add(origin, w, group_m=2, store_cache=0)
                add(origin, w, group_m=4, store_cache=0)
                for gm in (-16, -32):
                    add(origin, w, group_m=gm)
                for schedule in (1, 4, 8):
                    add(origin, w, schedule=schedule)
                add(origin, w, stage_k=32)
                add(origin, w, stage_k=32, store_cache=0)
                add(origin, w - 2)
            add(origin, 54, store_cache=1)
            add(origin, 54, right_cache_modifier=1)
            add(origin, 54, left_cache_modifier=1)
        sweet = controls(case_key("111/8192"))[0] | {"stage_k": 32}
        add(sweet, 22)
        add(sweet, 22, store_cache=0)
        add(sweet, 24, exchange=2)
        add(sweet, 44, exchange=2)
        add(sweet, 54, exchange=2)
    else:
        # Cross-check the smaller K32 wave-pair layout against the larger
        # panel's register pressure on K2048 and K4096.
        panel = base | {
            "group_tile_m": 64,
            "group_tile_n": 128,
            "stage_k": 32,
            "waves_m": 2,
            "waves_n": 2,
            "stages": 1,
            "schedule": 0,
        }
        add(panel, 22)
        add(panel, 44, exchange=2)
    return key, specs


if __name__ == "__main__":
    write(
        "long_search",
        dict(
            plan(sid, m)
            for sid, ms in (
                (109, (2048, 4096, 8192)),
                (110, (2048, 4096, 8192)),
                (24, (8192,)),
                (111, (256, 512, 1024, 1856, 2048, 4096, 6336, 8192)),
                (112, (2048, 4096, 8192)),
            )
            for m in ms
        ),
    )
