"""Screen mixed WMMA and native-order wave dots using ordered_pairs.py."""

from dataclasses import asdict
import random


def variants(m, aux):
    from lab1100.rdna_linear.projection import WMMAScheduleConfig
    from lab1100.rdna_linear.row_dot import RowDotConfig

    rng = random.Random(428375 + m * 119 + aux)
    seen = set()
    outputs = []
    choices = [
        (16, 1, 64),
        (16, 1, 128),
        (16, 1, 256),
        (32, 2, 512),
        (32, 1, 128),
        (32, 2, 64),
        (32, 2, 128),
        (32, 2, 256),
        (64, 2, 128),
        (64, 4, 128),
        (64, 4, 256),
        (128, 4, 128),
    ]

    def add(bn, wn, bk, policy, direct, cache, stages, order, j, unroll):
        c = WMMAScheduleConfig(
            group_tile_n=bn,
            waves_n=wn,
            stage_k=bk,
            right_cache_modifier=cache,
            pad=-1,
            group_m=1,
            schedule=policy,
            stages=stages,
            direct=direct,
            store_cache=0,
        )
        aux_cfg = RowDotConfig(cols=j, cache=6, reduction=4, unroll=unroll)
        area = stages * bk * ((0 if direct & 1 else 16) + (0 if direct & 2 else bn))
        if area >= 32768 or (c, aux_cfg, order) in seen:
            return
        seen.add((c, aux_cfg, order))
        outputs.append(
            dict(
                config=dict(
                    kernel="hybrid_pair", main=asdict(c), auxiliary=asdict(aux_cfg)
                ),
                order=order,
            )
        )

    for i, (bn, wn, bk) in enumerate(choices):
        for direct in [0, 1]:
            add(
                bn,
                wn,
                bk,
                (i + direct) % 3,
                direct,
                0 if direct else 6,
                1,
                direct,
                1,
                2 if m <= 3 else 1,
            )
    while len(outputs) < 48:
        bn, wn, bk = rng.choice(choices)
        add(
            bn,
            wn,
            bk,
            rng.randrange(6),
            rng.choice([0, 0, 1, 1, 2, 3]),
            rng.choice([0, 1, 3, 6]),
            rng.choice([1, 1, 2]),
            rng.randrange(3 if aux == 64 else 2),
            rng.choice([1, 1, 2]),
            rng.choice([1, 2, 4]),
        )
    return outputs
