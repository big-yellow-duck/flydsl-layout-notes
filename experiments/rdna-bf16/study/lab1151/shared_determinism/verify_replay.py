"""Verify the matched BF16 and Octave diagnostic from its saved artifacts."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

D = Path(__file__).resolve().parent
R = D.parents[1] / "lab1201"
B = R / "runs/bf16_repeat"


def checked(script, *args):
    status = subprocess.run(
        [sys.executable, "-B", str(script), *args],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    print(script.name, status.stdout.splitlines()[0])


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def totals(data, *names):
    return tuple(sum(int(r[k]) for r in data) for k in names)


def apu():
    checked(D / "report.py", "apu_shared_bf16_a", "apu_dpp_bf16_a")
    checked(D / "text_report.py", "apu_dpp_bf16_a")
    checked(D / "paired_attention.py", "apu_shared_bf16_a", "apu_shared_oct_a")
    checked(D / "m8_report.py", "--verify")
    checked(D / "m8_trace_report.py", "--verify")
    small = rows(D / "apu_dpp_bf16_a_summary.csv")
    large = rows(D / "apu_bf16_native8_a_summary.csv")
    exact = [
        r
        for r in small
        if r["batch"] != "8"
        and r["comparison"] == "vs_stock"
        and r["policy"] == "ordered"
    ]
    exact.extend(r for r in large if r["policy"] == "native")
    assert totals(
        exact,
        "decode_rows",
        "logits",
        "differing_rows",
        "differing_logits",
        "argmax_changes",
    ) == (2610, 2610 * 248320, 0, 0, 0)
    fast = [
        r
        for r in small
        if r["comparison"] == "vs_stock" and r["policy"] == "throughput"
    ]
    assert totals(fast, "decode_rows", "argmax_changes") == (2610, 80)
    assert totals(
        [r for r in fast if r["suite"] == "text"], "decode_rows", "argmax_changes"
    ) == (465, 18)
    assert totals(
        [
            r
            for r in small
            if r["batch"] != "8"
            and r["comparison"] == "vs_ordered"
            and r["policy"] == "dpp"
        ],
        "decode_rows",
        "argmax_changes",
    ) == (1042, 24)
    assert totals(
        [r for r in large if r["policy"] == "ascending"],
        "differing_rows",
        "argmax_changes",
    ) == (1568, 41)
    assert totals(
        [r for r in large if r["policy"] == "approx"],
        "differing_rows",
        "argmax_changes",
    ) == (1032, 4)
    assert all(r["same_bits"] == "1" for r in rows(D / "apu_dpp_bf16_a_reverse.csv"))
    matched = rows(D / "apu_shared_oct_a_paired_summary.csv")
    metrics = ("comparisons", "different_rows", "argmax_changes")
    for k, expected in [
        ("stock", (3502, 99)),
        ("ordered", (3501, 93)),
        ("throughput", (3502, 113)),
    ]:
        for backend in ("bf16", "octave_k3v3_compact"):
            data = [
                r
                for r in matched
                if r["policy"] == k
                and r["backend"] == backend
                and r["phase"] == "decode"
            ]
            assert len(data) == 2
            assert totals(data, *metrics) == (
                4290,
                *(expected if backend != "bf16" else (0, 0)),
            )
            assert totals(data, "through_31_different_rows") == (0,)
            if backend != "bf16":
                assert all(r["first_row"] == "32" for r in data)
    data = rows(D / "apu_shared_oct_a_short_prefix_summary.csv")
    oct_rows = [r for r in data if r["backend"] != "bf16"]
    assert totals([r for r in oct_rows if r["phase"] == "decode"], *metrics) == (
        7722,
        5357,
        106,
    )
    assert totals(
        [r for r in oct_rows if r["phase"] == "prefill"], "different_rows"
    ) == (0,)
    print(
        "gfx1151 verified 2610 native-order comparisons and 12870 matched repeats per attention backend"
    )


def r9700():
    checked(
        R / "model/bf16_repeat_report.py",
        "bfr_graph_s0",
        "bfr_graph_n0",
        "bfr_tree_n1",
        "bfr_tree_s1",
        "--stem",
        "verified",
        "--verify",
    )
    src = sha256((R / "sw_ordered/shared_fixed.py").read_bytes()).hexdigest()
    for i in (0, 1):
        log = (B / f"sw_exp_a{i}.log").read_text().splitlines()
        (r,) = [json.loads(s) for s in log if s.startswith('{"seed":')]
        assert (
            r["sha"] == src
            and r["tests"] == 36
            and r["counts"][0] == [0, 0, 0]
            and r["elements"] == [73728, 288, 589824]
        )
    repeat = rows(B / "verified_repeats.csv")
    assert all(
        r["captures"] == "2" and r["same_first_process"] == "True" for r in repeat
    )
    assert sum(r["earlier_launch"] == "True" for r in repeat) == 28
    assert totals(
        repeat,
        "repeat_positions",
        "different_runs",
        "different_elements",
        "different_top1",
    ) == (46080, 0, 0, 0)
    assert sum(int(r["batch"]) * 31 * (int(r["trials"]) - 1) for r in repeat) == 44640
    allrows = rows(B / "verified_contrasts.csv")
    match = [r for r in allrows if r["base"] == r["prefill"] + "_off"]
    fixed = [r for r in match if r["decode"] == "native_order"]
    assert all(r["bits_equal"] == "True" for r in fixed)
    native = [r for r in fixed if r["tag"].startswith("bfr_tree_")]
    assert len(native) == 16 and totals(
        native, "decode_positions", "elements", "top1"
    ) == (1860, 0, 0)
    for body, ref in [("stock", "g2_stock"), ("selector", "g2_off")]:
        base = [
            r
            for r in allrows
            if r["body"] == body
            and r["base"] == ref
            and r["prefill"] == "off"
            and r["decode"] == "native_order"
            and "tree" in r["tag"]
        ]
        assert len(base) == 4 and all(r["bits_equal"] == "True" for r in base)
        prefill = [
            r
            for r in allrows
            if r["body"] == body
            and r["decode"] == "off"
            and r["base"] == "off_off"
            and "graph" in r["tag"]
        ]
        assert totals(prefill, "positions", "top1") == (
            480,
            51 if body == "stock" else 60,
        )
        for pf in ("off", "fast"):
            out = []
            for method in ("fast", "reverse_order", "native_order"):
                arm = [
                    r
                    for r in match
                    if r["body"] == body
                    and r["prefill"] == pf
                    and r["decode"] == method
                    and ("graph" in r["tag"]) == (method == "fast")
                ]
                assert totals(arm, "decode_positions") == (465,)
                out.append(totals(arm, "top1")[0])
            print("gfx1201", body, pf, "fast, alternate, native top changes", out)
    (example,) = [
        r
        for r in rows(B / "verified_choices.csv")
        if r["tag"] == "bfr_graph_s0"
        and r["base"] == "off_off"
        and r["prefill"] == "off"
        and r["decode"] == "fast"
        and (r["batch"], r["request"], r["step"]) == ("4", "2", "17")
    ]
    assert (
        example["ref_correct"] == "True"
        and example["test_correct"] == "False"
        and round(float(example["confidence_ref"]), 6) == 0.993444
    )
    print(
        "gfx1201 verified 1860 native-order comparisons and 44640 FULL decode repeats"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This verifier requires Python assertions")
    apu()
    r9700()
    checked(D / "throughput_accuracy.py", "--verify")
