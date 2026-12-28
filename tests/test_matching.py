"""Geometric helper tests (continuous half-open IoU)."""

import unittest

import numpy as np

from hoi_diag.matching import box_iou


class MatchingTests(unittest.TestCase):
    def test_basic_iou(self):
        a = [[0, 0, 10, 10]]
        self.assertAlmostEqual(box_iou(a, a)[0, 0], 1.0)
        self.assertAlmostEqual(box_iou(a, [[20, 20, 30, 30]])[0, 0], 0.0)
        # half overlap: [0,0,10,10] vs [0,0,5,10] -> inter 50, union 100
        self.assertAlmostEqual(box_iou(a, [[0, 0,5, 10]])[0, 0], 0.5)
        # touching edges do not overlap
        self.assertAlmostEqual(box_iou(a, [[10, 0, 20, 10]])[0, 0], 0.0)

    def test_touching_and_one_pixel(self):
        # one-pixel-wide boxes: continuous IoU of identical boxes is 1.0
        self.assertAlmostEqual(box_iou([[5, 5, 6, 6]], [[5, 5, 6, 6]])[0, 0], 1.0)
        # a 1-pixel strip overlap of 10x10 vs 10x10 shifted by 9.999... is tiny
        v = box_iou([[0, 0, 10, 10]], [[9, 0, 19, 10]])[0, 0]
        self.assertAlmostEqual(v, 10.0 / (100 + 100 - 10), places=9)

    def test_shapes_and_empty(self):
        self.assertEqual(box_iou([], [[0, 0, 1, 1]]).shape, (0, 1))
        self.assertEqual(box_iou([[0, 0, 1, 1]], []).shape, (1, 0))
        m = box_iou([[0, 0, 10, 10]], [[0, 0, 5, 10], [0, 0, 4.99, 10]]) >= 0.5
        self.assertEqual(m.tolist(), [[True, False]])
        with self.assertRaises(ValueError):
            box_iou([[0, 0, 1]], [[0, 0, 1, 1]])

    def test_matrix_shape_and_symmetry(self):
        rng = np.random.default_rng(0)
        a = np.sort(rng.uniform(0, 100, (5, 2, 2)), axis=1).reshape(5, 4)
        b = np.sort(rng.uniform(0, 100, (7, 2, 2)), axis=1).reshape(7, 4)
        a = np.stack([a[:, 0], a[:, 1], a[:, 2], a[:, 3]], axis=1)
        # build valid boxes explicitly
        a = np.stack([np.minimum(a[:, 0], a[:, 2]), np.minimum(a[:, 1], a[:, 3]),
                      np.maximum(a[:, 0], a[:, 2]) + 1, np.maximum(a[:, 1], a[:, 3]) + 1], axis=1)
        b = np.stack([np.minimum(b[:, 0], b[:, 2]), np.minimum(b[:, 1], b[:, 3]),
                      np.maximum(b[:, 0], b[:, 2]) + 1, np.maximum(b[:, 1], b[:, 3]) + 1], axis=1)
        m = box_iou(a, b)
        self.assertEqual(m.shape, (5, 7))
        self.assertTrue(np.allclose(m, box_iou(b, a).T))
        self.assertTrue(np.all((m >= 0) & (m <= 1 + 1e-12)))


if __name__ == "__main__":
    unittest.main()
