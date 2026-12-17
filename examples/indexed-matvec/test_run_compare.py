"""Run with python3 -m unittest from the example directory."""
import unittest
from copy import deepcopy

from run_compare import check_reports


class ComparisonChecks(unittest.TestCase):
    def setUp(self):
        self.reports = []
        for routes in (("eager_ordinary", "grouped", "eager_sampled", "eager_sampled_prepared"),
                       ("pytorch_eager",), ("julia_blas",)):
            self.reports.append({
                "shape": {"l": 2, "r": 1, "g": 2, "rows": 2},
                "fixture_sha256": "fixture",
                "measurements": {
                    route: {
                        "first": {"y": [2., 3.], "loss": 13., "gradient": [1., 2., 0., 0.]},
                        "samples": [{"forward_ns": 200, "backward_ns": 100}],
                    }
                    for route in routes
                },
            })

    def check(self):
        return check_reports(self.reports, "fixture", self.reports[0]["shape"], 1)

    def test_identical_values(self):
        self.assertEqual(self.check(), 0.)

    def test_prepared_must_match(self):
        row = self.reports[0]["measurements"]["eager_sampled_prepared"]
        row["first"]["gradient"][-1] = 1.
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_implementation(self):
        del self.reports[0]["measurements"]["grouped"]
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_fixture(self):
        self.reports[1]["fixture_sha256"] = "different"
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_loss_or_incomplete_or_nonfinite_gradient(self):
        row = self.reports[2]["measurements"]["julia_blas"]
        original = deepcopy(row["first"])
        for change in ({"loss": 1.}, {"gradient": [1.]}, {"gradient": [1., 2., 0., 1.]},
                       {"gradient": [1., 2., 0., float("nan")]}, {"y": [3., 2.]}):
            row["first"] = {**original, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()

    def test_missing_measurement(self):
        self.reports[1]["measurements"]["pytorch_eager"]["samples"] = []
        with self.assertRaises(ValueError):
            self.check()
