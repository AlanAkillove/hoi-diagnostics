"""Geometric helpers: continuous half-open IoU and threshold matching."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def boxes_array(boxes: Sequence[Sequence[float]]) -> np.ndarray:
    """Return an ``(N, 4)`` float64 array for a sequence of ``[x1, y1, x2, y2]`` boxes."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"expected boxes with shape (N, 4), got {arr.shape}")
    return arr


def box_iou(boxes_a: Sequence[Sequence[float]], boxes_b: Sequence[Sequence[float]]) -> np.ndarray:
    """Pairwise continuous IoU for zero-based half-open ``xyxy`` boxes.

    Returns an ``(len(boxes_a), len(boxes_b))`` float64 matrix.  Degenerate or
    disjoint boxes yield 0.
    """
    a = boxes_array(boxes_a)
    b = boxes_array(boxes_b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(rb - lt, 0.0).prod(axis=-1)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0.0).prod(axis=-1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0.0).prod(axis=-1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
