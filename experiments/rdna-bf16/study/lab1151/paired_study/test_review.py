"""CPU checks for the two-control admission gates. No timings are recorded."""

import itertools
from unittest import TestCase

from stack_report import METHODS, PERMUTATIONS, stats

from review import decision, reference, validate


def case(seed, reverse):
    return {
        "clock": "hip_event_per_replay",
        "key": "gfx1151/8/9216/640/2048/2112/2112",
        "shape": [8, 9216, 640, 2048, 2112, 2112],
        "specs": [{}],
        "aa": True,
        "prior": [None, None],
        "rounds": 24,
        "layers": 1,
        "seed": seed,
        "reverse": reverse,
        "rank": None,
        "weights": {},
        "orders": [list(i) for i in itertools.permutations(range(4))],
        "bits": [[0, 0] for _ in range(4)],
        "repeat_bits": [[0, 0] for _ in range(4)],
        "errors": [[0.0, 0.0, 0.002, 0.002] for _ in range(4)],
        "read": [[v] * 24 for v in (100, 100, 97, 90)],
        "warm": [[v] * 24 for v in (50, 50, 48, 45)],
    }


class Gates(TestCase):
    def setUp(self):
        self.rows = [case(5, False), case(12, True)]

    def test_pass(self):
        for row in self.rows:
            validate(row, routes={}, require_one=True)
        self.assertEqual(decision(self.rows), "pass")

    def test_independent_loss(self):
        self.rows[0]["read"][2] = [88] * 24
        self.assertEqual(decision(self.rows), "timing")

    def test_aa_drift(self):
        self.rows[0]["warm"][1] = [55] * 24
        self.assertEqual(decision(self.rows), "timing")

    def test_small_mismatch(self):
        self.rows[1]["bits"][3][1] = 1
        self.assertEqual(decision(self.rows), "small_m_parity")

    def test_repeated_seed(self):
        self.rows[1]["seed"] = 5
        with self.assertRaises(AssertionError):
            decision(self.rows)

    def test_runner_mismatch(self):
        self.rows[1]["sources_hash"] = "other-timebase"
        with self.assertRaises(AssertionError):
            decision(self.rows)

    def test_invalid_metadata(self):
        for field, value in [
            ("clock", "host_span"),
            ("repeat_bits", [[1, 0]] * 4),
            ("orders", [[0, 1, 2, 3]] * 24),
            ("warm", [[float("nan")] * 24] * 4),
            ("prior", [{}, None]),
            ("bits", [[0, 0]] * 3 + [[0, 8 * 640 + 1]]),
            ("errors", [[0.001, float("nan"), 0.0, 0.0]] * 4),
        ]:
            with self.subTest(field=field), self.assertRaises(AssertionError):
                validate({**self.rows[0], field: value}, routes={}, require_one=True)

    def test_shape_specific_controls(self):
        routes = {"gfx1151/8/640/2048/2112": {"kernel": "x"}}
        self.assertEqual(
            reference(self.rows[0]["key"], routes), [None, {"kernel": "x"}]
        )


class StackStats(TestCase):
    def setUp(self):
        self.group = {
            rank: {
                "m": 16,
                "tp": 2,
                "seed": 11 + rank,
                "routes": {"gdn": True, "qsa": False},
                "max_rel_l2": {"paired": 0.001},
                "max_fp32_sample": {"paired": 0.002},
                "orders": PERMUTATIONS,
                "times": {
                    k: [v] * 24
                    for k, v in zip(METHODS, (100, 100, 95, 90), strict=True)
                },
            }
            for rank in (0, 1)
        }

    def test_stack_controls(self):
        row = stats(self.group)
        self.assertEqual(row["paired_layers"], 30)
        self.assertEqual(row["vs_single_signal"], "above_drift")
        self.group[1]["times"]["repeat"] = [96] * 24
        self.assertEqual(stats(self.group)["vs_single_signal"], "positive")
        self.group[0]["times"]["paired"] = [96] * 24
        self.assertEqual(stats(self.group)["vs_single_signal"], "mixed_or_slower")

    def test_stack_coverage(self):
        self.group[0]["routes"]["gdn"] = False
        with self.assertRaises(AssertionError):
            stats(self.group)
        self.group[1]["routes"]["gdn"] = False
        self.assertEqual(stats(self.group)["vs_single_signal"], "no_pair")
