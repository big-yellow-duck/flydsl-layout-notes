"""Follow up on the two-CTA N=272 layout at Qwen4 prefill lengths."""

import argparse
import json
import random
from plans import dump, runs


def candidates(m):
    rng = random.Random(m * 7 + 125391)
    pool = []
    # The 48x144 config won at M1856/2048/4096/8192 during discovery.
    # Keep coverage of both K stages and all legal schedule families.
    for bm, bn, wm, wn in (
        (48, 144, 1, 3),
        (96, 144, 2, 3),
        (96, 96, 2, 2),
        (48, 96, 1, 2),
    ):
        for bk in (32, 64):
            for st in (1, 2):
                height = 32 * wm * wn // (bk // 8)
                if bm % height or bn % height or (bm + bn) * bk * st > 32768:
                    continue
                for schedule in range(17):
                    if schedule >= 10 and st != 2:
                        continue
                    item = dict(
                        kernel="pipeline",
                        group_tile_m=bm,
                        group_tile_n=bn,
                        stage_k=bk,
                        waves_m=wm,
                        waves_n=wn,
                        group_m=4,
                        group_n=-2,
                        stages=st,
                        pad=-1,
                        schedule=schedule,
                        left_cache_modifier=0,
                        right_cache_modifier=0,
                        rotate=1,
                        specialize=0,
                        store_cache=3,
                    )
                    if (
                        bm == 48
                        and bn == 144
                        and bk == 64
                        or schedule in (1, 8, 11, 14)
                    ):
                        yield item
                    for group, pc, rot, ac, bc, spec in (
                        (-4, 2, 0, 0, 3, 1),
                        (8, -2, 2, 6, 0, 1),
                        (2, 2, 3, 0, 6, 0),
                        (8, 1, 0, 1, 0, 2),
                        (4, -1, 1, 6, 1, 0),
                    ):
                        pool.append(
                            dict(
                                item,
                                group_m=group,
                                group_n=pc,
                                rotate=rot,
                                left_cache_modifier=ac,
                                right_cache_modifier=bc,
                                specialize=spec,
                            )
                        )
    rng.shuffle(pool)
    pool.sort(
        key=lambda v: (
            v["group_tile_n"] != 144 and rng.random() < 0.7,
            v["group_tile_m"] != 48 and rng.random() < 0.6,
        )
    )
    yield from pool[:106]


def build():
    seen = json.loads((runs / "hc_tiles_grid.json").read_bytes())
    cases = {}
    for m in (1024, 1856, 2048, 4096, 6336, 8192):
        k = f"gfx1151/{m}/272/8192/8256"
        configs = [c for c in candidates(m) if c not in seen[k]]
        assert configs and len({json.dumps(c, sort_keys=True) for c in configs}) == len(
            configs
        )
        cases[k] = configs
    dump("hc_long_raw", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prune", action="store_true")
    if parser.parse_args().prune:
        from addons import prune

        prune("hc_long")
    else:
        build()
