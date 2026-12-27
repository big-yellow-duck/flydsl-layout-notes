"""Exercise group boundaries, split reductions, padding and per-channel scales."""

from dataclasses import replace

import torch
from grouped import prepare_grouped
from wave_n import Trial, matmul_fp8, prepare_fixed, trials


def check(n, k, cases):
    codes = torch.arange(n * k).byte().reshape(n, k)
    codes[(codes & 127) == 127] = 0
    b = codes.cuda()
    w = prepare_fixed(b, "rotated")
    s = 2.0 ** (torch.arange(n, device="cuda").float() % 5 - 2)
    for m, names in cases:
        x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
        idx = (k - 1 - torch.arange(m, device="cuda") * 17) % k
        x[torch.arange(m, device="cuda"), idx] = 1
        expected = (b.view(torch.float8_e4m3fn).float()[:, idx].T * s).bfloat16()
        guard = torch.full((m * n + 32,), -99, device=x.device, dtype=x.dtype)
        y = guard[16:-16].view(m, n)
        choices = trials(w, m)
        if w.padded[1] != k:
            assert all(t.operand_path != "registers" for t in choices.values())
        for name in names:
            config = choices[name]
            tw = Trial(**vars(w), tile=config, rows=m)
            assert tw.data is w.data
            y.fill_(float("nan"))
            assert matmul_fp8(x, tw, s[:, None], out=y) is y
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
            assert (guard[:16] == -99).all().item() and (
                guard[-16:] == -99
            ).all().item()
        print(n, k, m, names, "pass", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    sample = prepare_fixed(torch.zeros((128, 1024), device="cuda", dtype=torch.uint8))
    assert not trials(sample, 8)
    grouped = prepare_grouped(
        torch.zeros((128, 1024), device="cuda", dtype=torch.uint8)
    )
    for m in (8, 16, 32, 33, 64, 65, 128, 512):
        assert grouped.schedule(m) == sample.schedule(m)
    # Two private 256x64 activation panels alone would fill the LDS.
    try:
        replace(
            sample.schedule(256), wave_groups_n=2, waves_n=1, operand_path="private"
        )
    except ValueError as e:
        assert "LDS capacity" in str(e)
    else:
        raise AssertionError("oversized private panels accepted")
    for tile, groups in (
        (sample.schedule(8), 2),
        (sample.schedule(32), 3),
        (sample.schedule(32), 2),
    ):
        try:
            replace(tile, wave_groups_n=groups)
        except ValueError:
            continue
        raise AssertionError("invalid group configuration accepted")
    check(
        127,
        1024,
        [
            (13, ("reg2", "private2", "shared2")),
            (61, ("reg2", "private2")),
            (97, ("coop2", "coop4")),
        ],
    )
    check(
        255,
        1019,
        [(29, ("shared2", "private2")), (511, ("coop2", "coop4", "private-half2"))],
    )
    check(5247, 512, [(21, ("reg4",)), (53, ("coop2",))])
    print("All N-group checks passed.")
