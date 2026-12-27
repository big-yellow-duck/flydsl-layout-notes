"""Second sweep guided by register pressure and load traffic in the first profile."""

import argparse
from dataclasses import replace

import torch
from strategies import SEEDS, direct, run


def refine(m, t):
    if m <= 64:
        # Reduce the number of simultaneously live K16 fragments, then
        # expose two iterations without changing the K partition boundaries.
        for k, u in ((16, 1), (16, 2), (64, 1)):
            tile = direct(t, k=k)
            for p in ("none", "b"):
                yield f"reg-{k}-u{u}-{p}", replace(tile, prefetch=p, k_unroll=u)
        if m <= 32:
            # Keep N16 to expose additional groups, and split across four waves.
            for side in ("a", "b"):
                for k in (64, 128):
                    yield (
                        f"{side}-k{k}",
                        replace(
                            t,
                            block_n=16,
                            waves_m=1,
                            waves_n=1,
                            stage_k=k,
                            operand_path=side + "_registers",
                            lds_mode="swizzle",
                            split_k=4,
                            overlap=False,
                        ),
                    )
        else:
            # Direct B repeats its decode across every M wave. Use one M
            # wave and distribute N across two or four cooperating waves.
            for n, wn in ((64, 2), (128, 4)):
                for k in (32, 64):
                    yield (
                        f"b-n{n}-k{k}",
                        replace(
                            t,
                            block_n=n,
                            waves_m=1,
                            waves_n=wn,
                            wave_groups_n=1,
                            stage_k=k,
                            split_k=1,
                            operand_path="b_registers",
                            lds_mode="swizzle",
                            lds_buffer_stages=1,
                            overlap=False,
                            stagger_k=0,
                        ),
                    )
        return

    # Keep 32 rows per wave. Eight M waves halve each accumulator on
    # the 256-row block, and a K8 atom avoids redundant B conversion.
    for bm in (128, 256):
        for bk in (32, 64):
            for slots in (1, 2):
                blocks = m // bm
                config = replace(
                    t,
                    block_m=bm,
                    block_n=128,
                    stage_k=bk,
                    waves_m=bm // 32,
                    waves_n=2,
                    operand_path="a_registers",
                    overlap=True,
                    stagger_k=64,
                    lds_buffer_stages=slots,
                    group_m=min(4, blocks),
                    decode_order="k8" if (bm, bk) == (256, 32) else "even",
                )
                yield f"a-m{bm}-k{bk}-x{slots}", config


def per_step(m, t):
    """Load just one A fragment while B is cooperatively staged in LDS."""
    yield "step", replace(t, operand_path="a_step")
    yield "step-double", replace(t, operand_path="a_step", lds_buffer_stages=2)
    if m >= 512:
        yield "step-128", replace(t, block_m=128, operand_path="a_step")
        yield "step-8waves", replace(t, waves_m=8, operand_path="a_step")
        yield (
            "step-8waves-double",
            replace(t, waves_m=8, operand_path="a_step", lds_buffer_stages=2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-step", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for source in ("out", "qkv"):
        if args.per_step:
            run(source, "step", 0, (128, 512), "step", per_step, SEEDS, True)
            continue
        run(source, "refine", 0, (16, 32, 64, 512), "refine", refine)
