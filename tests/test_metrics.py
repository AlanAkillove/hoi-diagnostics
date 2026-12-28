"""Multi-label metrics tests."""

import unittest

import numpy as np

from hoi_diag.metrics import (
    average_precision,
    f1_score_binary,
    multilabel_report,
)


class MetricsTests(unittest.TestCase):
    def test_average_precision_known_values(self):
        ap = average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
        # thresholds: .9 -> P1 R.5 ; .8 no recall change ; .7 -> P 2/3, R 1
        self.assertAlmostEqual(ap, 0.5 * 1.0 + 0.5 * (2.0 / 3.0), places=12)
        self.assertAlmostEqual(average_precision([1, 0], [0.9, 0.1]), 1.0)
        self.assertAlmostEqual(average_precision([0, 1], [0.9, 0.1]), 0.5)

    def test_average_precision_ties_grouped(self):
        # tied scores are a single threshold: P = 1/2, R = 1 -> AP = 0.5
        self.assertAlmostEqual(average_precision([1, 0], [0.5, 0.5]), 0.5)

    def test_average_precision_undefined(self):
        self.assertIsNone(average_precision([1, 1], [0.9, 0.1]))  # no negatives
        self.assertIsNone(average_precision([0, 0], [0.9, 0.1]))  # no positives
        self.assertIsNone(average_precision([], []))

    def test_average_precision_matches_sklearn(self):
        try:
            from sklearn.metrics import average_precision_score
        except Exception:  # pragma: no cover - sklearn is optional
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(3)
        for _ in range(5):
            n = 60
            y = rng.integers(0, 2, n)
            if y.sum() in (0, n):
                y[0], y[1] = 0, 1
            s = np.round(rng.uniform(0, 1, n), 1)  # quantised -> many ties
            self.assertAlmostEqual(average_precision(y, s), average_precision_score(y, s), places=12)

    def test_f1_score_binary(self):
        self.assertEqual(f1_score_binary([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertEqual(f1_score_binary([1, 0], [0, 0]), 0.0)
        self.assertEqual(f1_score_binary([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(f1_score_binary([1, 1, 0], [1, 0, 0]), 2.0 / 3.0)

    def test_multilabel_report_masks_and_denominators(self):
        # 4 rows, 3 classes; class "b" has only positives, "c" only negatives -> undefined
        y = np.array([[1, 1, 0],
                      [0, 1, 0],
                      [0, 1, 0],
                      [1, 1, 0]], dtype=bool)
        p = np.array([[0.9, 0.8, 0.2],
                      [0.1, 0.9, 0.3],
                      [0.4, 0.7, 0.1],
                      [0.6, 0.5, 0.0]])
        mask = np.ones((4, 3), dtype=bool)
        mask[1, 0] = False  # unknown entry excluded from every statistic
        rep = multilabel_report(y, p, mask, ["a", "b", "c"], primary_classes=["a", "b", "c"])
        per = {r["class"]: r for r in rep["per_class"]}
        self.assertEqual(per["a"]["entries"], 3)
        self.assertEqual(per["a"]["positive"], 2)
        self.assertEqual(per["a"]["negative"], 1)
        self.assertTrue(per["a"]["defined"])
        self.assertFalse(per["b"]["defined"])  # all positive -> undefined
        self.assertIsNone(per["b"]["ap"])
        self.assertFalse(per["c"]["defined"])  # all negative -> undefined
        self.assertEqual(rep["undefined_primary_classes"], ["b", "c"])
        self.assertEqual(rep["macro_classes"], ["a"])
        self.assertAlmostEqual(rep["macro_AP"], per["a"]["ap"])
        # pooled micro excludes nothing, uses masked entries only
        self.assertEqual(rep["micro_entries"], int(mask.sum()))
        self.assertEqual(rep["micro_positive"], int(y[mask].sum()))
        self.assertIsNotNone(rep["micro_AP"])
        self.assertIsNotNone(rep["BCE"])
        self.assertIsNotNone(rep["Brier"])
        self.assertIsNotNone(rep["ECE"])

    def test_multilabel_report_exclude_from_micro_and_ece(self):
        y = np.array([[0], [1], [0], [0]], dtype=bool)
        p = np.array([[0.05], [0.95], [0.05], [0.95]])
        mask = np.ones_like(y)
        rep = multilabel_report(y, p, mask, ["x"], bins=10)
        # bin 0: two entries p=.05 with labels 0,0 -> conf .05, freq 0, weight 2/4
        # bin 9: two entries p=.95 with labels 1,0 -> conf .95, freq .5, weight 2/4
        expected_ece = 0.5 * 0.05 + 0.5 * 0.45
        self.assertAlmostEqual(rep["ECE"], expected_ece, places=12)
        self.assertEqual(rep["ECE_bins"][0]["count"], 2)
        self.assertEqual(rep["ECE_bins"][9]["count"], 2)
        # BCE / Brier sanity vs manual values
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        bce = float(np.mean(-(y * np.log(pc) + (~y) * np.log(1 - pc))))
        self.assertAlmostEqual(rep["BCE"], bce, places=12)
        self.assertAlmostEqual(rep["Brier"], float(np.mean((p - y) ** 2)), places=12)

    def test_micro_excludes_null_class(self):
        y = np.array([[1, 0], [0, 1], [0, 0]], dtype=bool)
        p = np.array([[0.9, 0.9], [0.1, 0.1], [0.2, 0.2]])
        mask = np.ones_like(y)
        rep = multilabel_report(y, p, mask, ["hold", "no_interaction"], exclude_from_micro={"no_interaction"})
        self.assertEqual(rep["micro_entries"], 3)  # only the "hold" column
        self.assertEqual(rep["micro_positive"], 1)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            multilabel_report(np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 2)), ["a", "b"])
        with self.assertRaises(ValueError):
            multilabel_report(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), ["a"])
        with self.assertRaises(ValueError):
            multilabel_report(np.zeros((2, 2)), np.full((2, 2), np.nan), np.ones((2, 2)), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
