"""Check the published lookup, paired evidence, guards and GPU results."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from variant_selector import linear, select_config
from variants import FAMILIES

ROOT = Path(__file__).parent


def rows(name):
    with (ROOT / name).open() as f:
        yield from csv.DictReader(f)


def table_cases():
    catalog = {
        (int(r["id"]), int(r["m"])): (int(r["m"]), int(r["n"]), int(r["k"]))
        for r in rows("baseline.csv")
    }
    assert len(catalog) == len(set(catalog.values())) == 1853
    settings = {"vllm": None}
    for label, fields in json.loads((ROOT / "presets.json").read_text()).items():
        settings[label] = FAMILIES[fields.pop("kernel")](**fields)
    assert len(settings) == len(set(settings.values()))
    records = {}
    for r in rows("measurements.csv"):
        shape = catalog[int(r["id"]), int(r["m"])]
        key = (shape, int(r["gpu"]), r["mode"])
        assert key not in records
        records[key] = r["route"]
        assert float(r["fp32_l2"]) < 0.003 and float(r["full_l2"]) < 0.006
        if r["route"] == "vllm":
            assert r["vllm_us"] == r["selected_us"]
        else:
            assert min(float(r["saved_pct"]), float(r["paired_pct"])) >= 1
            assert int(r["rounds"]) >= 24 and int(r["wins"]) >= 0.75 * int(r["rounds"])
            if r["selected_us"] != r["previous_us"]:
                assert float(r["previous_paired_pct"]) > 0
                assert int(r["previous_wins"]) > int(r["rounds"]) / 2
    shapes = defaultdict(list)
    seen = set()
    for row in rows("routes.csv"):
        shape = tuple(int(row[ax]) for ax in ("m", "n", "k"))
        assert shape not in seen
        seen.add(shape)
        for reuse in (False, True):
            label = row["repeat" if reuse else "default"]
            cfg = select_config(*shape, reuse_weights=reuse)
            assert cfg == settings[label]
            if cfg is not None:
                shapes[cfg].append((*shape, reuse))
        for gpu in (0, 1):
            assert records.pop((shape, gpu, "first")) == row["default"]
            assert records.pop((shape, gpu, "hot")) == row["default"]
            if row["repeat"] != row["default"]:
                assert records.pop((shape, gpu, "repeat")) == row["repeat"]
    assert seen == set(catalog.values()) and not records
    assert set(shapes) == set(settings.values()) - {None}
    for reuse in (False, True):
        assert select_config(33, 151936, 2048, reuse_weights=reuse) is None
        assert select_config(8, 32, 15, reuse_weights=reuse) is None
    print(
        f"Verified both policies on {len(seen)} exact shapes and {len(shapes)} configurations"
    )
    return shapes


def expect_fallback(a, b, bias=None):
    def original(x, weight, offset):
        assert x is a and weight is b and offset is bias
        return x

    for reuse in (False, True):
        assert linear(a, b, original, bias, reuse_weights=reuse) is a


def check_guards(m, n, k):
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(n, k, dtype=a.dtype, device=a.device)
    bias = torch.zeros(n, device=a.device, dtype=a.dtype)
    expect_fallback(a, w, bias)
    expect_fallback(a.float(), w.float())
    expect_fallback(a, w.T.contiguous().T)
    expect_fallback(a, w._neg_view())
    expect_fallback(
        a, torch.empty(n * k + 1, device=a.device, dtype=w.dtype)[1:].view(n, k)
    )
    with torch.autocast("cuda", dtype=a.dtype):
        expect_fallback(a, w)
    expect_fallback(a.requires_grad_(), w)
    expect_fallback(a.detach().cpu(), w.cpu())


@torch.inference_mode()
def check_device(shapes):
    def unexpected(x, weight, bias):
        raise AssertionError("Expected the published kernel")

    torch.manual_seed(145)
    for cfg, cases in shapes.items():
        m, n, k, reuse = min(cases, key=lambda x: x[0] * x[1] * x[2])
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device=a.device, dtype=a.dtype)
        y = linear(a, w, unexpected, reuse_weights=reuse)
        assert y.dtype == a.dtype and y.shape == (m, n) and y.is_contiguous()
        for col in range(0, n, 8192):
            part = w[col : col + 8192].float()
            for start in range(0, m, 1024):
                ref = a[start : start + 1024].float() @ part.T
                err = (
                    y[start : start + 1024, col : col + 8192].float() - ref
                ).norm() / ref.norm()
                assert err < 0.003, (cfg, float(err))
        del a, w, y, part, ref
    a = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, 256, device="cuda", dtype=a.dtype)
    expect_fallback(a, b)
    print("All GPU configuration checks passed")


if __name__ == "__main__":
    choices = table_cases()
    if "--table-only" not in sys.argv:
        small = min(
            (r for cases in choices.values() for r in cases if not r[3]),
            key=lambda x: x[0] * x[1] * x[2],
        )
        check_guards(*small[:3])
        check_device(choices)
