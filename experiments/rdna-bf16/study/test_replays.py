"""Offline controls for the 120-projection, ordered and fixed-prefix reports."""

import csv
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lab1151.sequence_report import ordered, stack
import replay_evidence


def stack_record(seed=247, fast=75):
    us = dict(a=100, b=100, independent=80, prior=90, worker=fast)
    return dict(
        tp=1,
        m=2,
        actual=True,
        seed=seed,
        pairs=["gdn"],
        specs={"sample": None},
        errors={k: 0.0001 for k in us},
        samples={k: [v] * 120 for k, v in us.items()},
        order=list(itertools.permutations(us)),
    )


class ReplayTests(unittest.TestCase):
    def test_stack(self):
        row = stack([stack_record(), stack_record(301, 79)])
        self.assertAlmostEqual(row["stock_saved_pct"], 23)
        self.assertAlmostEqual(row["independent_min_saved_pct"], 1.25)
        self.assertEqual(row["stock_min_wins"], 120)
        expected = {
            ("gfx1151", "GDN", "TP1", 2): True,
            ("gfx1151", "QSA", "TP1", 2): False,
        }
        summary = replay_evidence.unpack("gfx1151", row, expected)
        self.assertEqual(summary["gdn_paired"], 30)
        self.assertEqual(summary["qsa_paired"], 0)
        expected[("gfx1151", "QSA", "TP1", 2)] = True
        with self.assertRaisesRegex(ValueError, "Outdated pair"):
            replay_evidence.unpack("gfx1151", row, expected)

    def test_combined_control_is_not_a_win_in_both_runs(self):
        r = stack((stack_record(), stack_record(526, 83)))
        self.assertGreater(r["independent_saved_pct"], 0)
        self.assertLess(r["independent_min_saved_pct"], 0)
        self.assertEqual(r["independent_min_wins"], 0)

    def test_roofline_keeps_replicated_qsa_and_counts_shared_activations_once(self):
        rates = dict(read_gbs=640, wmma_tflops=170)

        def row(tp, m):
            return replay_evidence.reference(
                dict(tp=tp, m=m, worker_us=4000, stock_us=5000), rates
            )

        one, two = row(1, 8), row(2, 8)
        self.assertEqual(
            two["weight_bytes"] * 2 - one["weight_bytes"], 10 * 640 * 2048 * 2
        )
        self.assertEqual(
            one["read_bytes"] - one["weight_bytes"], 2 * 8 * (2048 + 4096) * 40
        )
        self.assertEqual(one["logical_flops"], 8 * one["weight_bytes"])
        self.assertEqual(row(1, 512)["ideal_limit"], "WMMA")
        self.assertEqual(one["ideal_limit"], "read")

    def test_invalid_permutations_and_shapes(self):
        for defect in ("order", "seed", "nan", "accuracy", "specs"):
            a = stack_record()
            b = stack_record(786)
            if defect == "order":
                b["order"][0] = b["order"][1]
            if defect == "seed":
                b["seed"] = a["seed"]
            if defect == "nan":
                a["samples"]["b"][0] = float("nan")
            if defect == "accuracy":
                b["errors"]["worker"] = 1
            if defect == "specs":
                b["specs"] = {}
            with self.subTest(defect=defect), self.assertRaises(AssertionError):
                stack((a, b))

    def test_ordered(self):
        for n in (3, 4):
            order = list(itertools.permutations(range(n)))
            data = dict(times=[[v] * len(order) for v in [100, 100, 70, 85][:n]])
            row = dict(
                m=2,
                mode="graph",
                projections=362,
                streams=2,
                shapes={},
                active=71,
                paired_calls=30 if n == 4 else 0,
                paired_gdn=30 if n == 4 else 0,
                paired_qsa=0,
                lm_heads=2,
                head_active=True,
                head_changed=0,
                max_rel_l2=0.00002,
                head_l2=0.0004,
                dense=data,
                with_head=data,
                order=order,
            )
            a, b = ordered([dict(row, seed=1), dict(row, seed=2)])
            self.assertAlmostEqual(a["stock_saved_pct"], 30)
            self.assertEqual("independent_us" in b, n == 4)
            self.assertEqual(b["max_relative_l2"], 0.0004)

    def test_mismatched_quality_total(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "fixed.csv"
            with path.open("w") as f:
                w = csv.writer(f)
                w.writerow(["test", "suite", "positions", "matches", "agreement_pct"])
                w.writerow(["teacher_final", "text", 475, 475, 100])
            with self.assertRaises(AssertionError):
                replay_evidence.quality(path, False)
            with self.assertRaises(AssertionError):
                replay_evidence.quality(path, True)


if __name__ == "__main__":
    unittest.main()
