"""CPU-only coverage and two-rank report checks. Use the openpyxl environment."""

import csv
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import measurements
import shape_coverage as coverage


class ShapeCoverageTests(unittest.TestCase):
    def test_separate_controls_stay_separate(self):
        r = dict(m=4, n=2048, k=1024)
        ceiling = dict(read_gbs=250, wmma_tflops=40)
        a = dict(control_us=80, active_us=60, warm_control_us=64, warm_active_us=48)

        def result(mode, screen=False):
            return coverage.case_times(r, a, mode, screen, ceiling)

        self.assertEqual(result("selected")["saved_pct"], 25)
        self.assertEqual(result("stock")["warm_saved_pct"], 0)
        self.assertIsNone(result("plain")["policy_estimate_us"])
        self.assertIsNone(result("stock", True)["stock_us"])
        self.assertIsNone(result("pending")["reference_pct"])

    def test_ranges_preserve_gaps(self):
        ms = [1, 2, 3, 5, 5, 6, 8, 16, 32, 64, 1856, 2048]
        self.assertEqual(coverage.m_values(ms), "1–3, 5, 6, 8, 16, 32, 64, 1856, 2048")

    def test_alternate_pitches_and_screens(self):
        def reports(arch, *, strict):
            if arch != "1100":
                return
            for s, accepted in ((2112, True), (2048, False)):
                yield (
                    "results.csv",
                    {
                        "source": "vllm",
                        "id": 4,
                        "mode": "graph",
                        "m": 8,
                        "n": 248320,
                        "k": 2048,
                        "stride": s,
                        "selected": str(int(accepted)),
                        "config": "{}",
                        "key": f"gfx1100/8/248320/2048/{s}",
                        "rounds": 24 if accepted else 5,
                        "status": "ship_new" if accepted else "stock_screen",
                        "evidence": "pilot",
                        "trial_kernel": "dot",
                    },
                )

        active = [
            {
                "arch": "gfx1100",
                "source": "vllm",
                "mode": "graph",
                "key": "gfx1100/8/248320/2048/2112",
                "kernel": "dot",
                "config": "{}",
            }
        ]
        with patch.object(measurements, "evidence", reports):
            records = coverage.collect(active)
            with self.assertRaises(ValueError):
                coverage.collect([])
        self.assertEqual(
            [(r["stage"], r["decision"]) for r in records],
            [("validation", "selected"), ("screen", "stock")],
        )
        groups = list(coverage.groups(records))
        self.assertEqual(len({shape["id"] for shape, *_ in groups}), 175)
        target = [
            (mode, cells[1][0], len(cells[1][1]))
            for shape, src, mode, _, cells in groups
            if int(shape["id"]) == 4
        ]
        self.assertEqual(
            target,
            [
                ("graph", 2112, 1),
                ("eager", 2112, 0),
                ("graph", 2048, 1),
                ("eager", 2048, 0),
            ],
        )

    def test_preview_allows_a_pending_lab(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(measurements, "root", Path(d)),
        ):
            self.assertEqual(list(measurements.evidence("1151", strict=False)), [])
            with self.assertRaises(FileNotFoundError):
                list(measurements.evidence("1151"))

    @unittest.skipUnless(find_spec("openpyxl"), "requires workbook environment")
    def test_tp2_controls_and_guard(self):
        from tuning_tracker import tp_values

        def sample(guarded, passes):
            row = {
                "arch": "gfx1201",
                "id": 127,
                "m": 64,
                "n_per_rank": 100512,
                "k": 2304,
                "rounds": 24,
                "collective": "all_gather",
                "plain": True,
                "capped": True,
                "guarded": guarded,
                "active_path": "pre" if passes else "post",
                "post_beats_stock": True,
                "pre_beats_both": passes,
                "stock_vs_after_pass": True,
                "stock_vs_before_pass": True,
                "after_vs_before_pass": passes,
                "post_argmax_changes": 0,
                "pre_argmax_changes": 0,
                "post_rel_l2": 1e-6,
                "pre_rel_l2": 2e-6,
            }
            for tag, ref, latency in (
                ("stock_vs_after", 100, 90),
                ("stock_vs_before", 110, 77),
                ("after_vs_before", 92, 80),
            ):
                for suffix in ("", "_warm"):
                    prefix = tag + suffix
                    row[prefix + "_control_us"] = ref
                    row[prefix + "_candidate_us"] = latency
                    row[prefix + "_saved_pct"] = 100 * (1 - latency / ref)
            return row

        active = [
            {
                "arch": "gfx1201",
                "source": src,
                "mode": "eager",
                "key": "gfx1201/64/100512/2304/2304",
            }
            for src in ("logits", "capped")
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "lab1201/runs/capped/tp.csv"
            p.parent.mkdir(parents=True)

            def write_row(row):
                with p.open("w") as f:
                    w = csv.DictWriter(f, fieldnames=row)
                    w.writeheader()
                    w.writerow(row)

            for guarded, passes in (("", True), (True, False), (True, True)):
                row = sample(guarded, passes)
                write_row(row)
                (r,) = coverage.tp_results(root, active)
                values = tp_values(r)
                self.assertEqual(len(values), 32)
                self.assertEqual(
                    values[7:9], [110, 77] if guarded and passes else [100, 90]
                )
                self.assertEqual(
                    values[14], "Active" if guarded and passes else "Experimental"
                )
                self.assertEqual(values[15:17], [92, 80])
                self.assertEqual(values[24:27], ["FlyDSL", 100, 90])
                with self.assertRaises(ValueError):
                    coverage.tp_results(root, [])
            fallback = dict(
                sample(True, False),
                active_path="stock",
                stock_vs_after_pass=False,
                post_beats_stock=False,
            )
            write_row(fallback)
            (stock,) = coverage.tp_results(root, active)
            values = tp_values(stock)
            self.assertEqual(values[6:12], ["Stock", 100, None, None, None, "Stock"])
            self.assertEqual(values[24:27], ["FlyDSL", 100, 90])
            self.assertEqual(values[29:32], ["Fail", 0, 1e-6])
            for field, invalid in (
                ("collective", "gather"),
                ("pre_argmax_changes", 1),
                ("after_vs_before_pass", False),
                ("active_path", "stock"),
            ):
                write_row({**row, field: invalid})
                with self.assertRaises(ValueError):
                    coverage.tp_results(root, active)
