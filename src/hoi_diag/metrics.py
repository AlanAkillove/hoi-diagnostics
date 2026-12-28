"""Multi-label action metrics with explicit masks, denominators and calibration.

The discipline (inherited from the original CoViR-HOI metrics):

* every class reports its own positive/negative support; AP and F1 are
  ``None`` unless the class has both positives and negatives (no silent
  zero-division);
* the macro average is taken over an explicitly *fixed* class list; classes
  that cannot be defined are listed separately instead of silently changing
  the denominator;
* AP ranks by score (ties are handled by grouping equal scores);
* BCE / Brier / ECE are computed on the pooled masked entries, ECE with 15
  equal-width bins by default.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

DEFAULT_THRESHOLD = 0.5
DEFAULT_ECE_BINS = 15


def average_precision(y_true: Sequence, scores: Sequence) -> float | None:
    """Tie-aware step-interpolated AP, or ``None`` when undefined.

    Returns ``None`` unless the class has at least one positive *and* one
    negative.  Ties are handled by grouping equal scores at a single
    threshold (same definition as scikit-learn's ``average_precision_score``).
    """
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size == 0:
        return None
    positives = int(y.sum())
    negatives = int(y.size - positives)
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted.astype(np.int64))
    fp = np.cumsum((~y_sorted).astype(np.int64))
    group_ends = np.flatnonzero(np.r_[s_sorted[:-1] != s_sorted[1:], True])
    prec = tp[group_ends] / (tp[group_ends] + fp[group_ends])
    rec = tp[group_ends] / positives
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def f1_score_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Binary F1 with zero-division defined as 0."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2.0 * tp / denom


def multilabel_report(
    y: Sequence,
    probabilities: Sequence,
    mask: Sequence,
    class_names: Sequence[str],
    primary_classes: Iterable[str] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    bins: int = DEFAULT_ECE_BINS,
    exclude_from_micro: Iterable[str] = (),
) -> dict[str, Any]:
    """Per-class AP/F1 plus macro/micro aggregates and calibration metrics.

    Parameters
    ----------
    y : (N, C) bool array
        Binary labels.
    probabilities : (N, C) float array
        Scores/probabilities in ``[0, 1]``.
    mask : (N, C) bool array
        Entries where ``mask`` is False are unknown and excluded everywhere.
    class_names : sequence of C names
    primary_classes : optional fixed list of class names for the macro
        average.  Defaults to every class that has both positives and
        negatives.  Classes in the list that end up undefined are reported in
        ``undefined_primary_classes``.
    threshold : F1 decision threshold.
    bins : number of ECE bins.
    exclude_from_micro : class names excluded from the pooled micro metrics
        and calibration curves (e.g. a null class).
    """
    y_arr = np.asarray(y, dtype=bool)
    p_arr = np.asarray(probabilities, dtype=np.float64)
    m_arr = np.asarray(mask, dtype=bool)
    if y_arr.ndim != 2 or p_arr.shape != y_arr.shape or m_arr.shape != y_arr.shape:
        raise ValueError(f"y/probabilities/mask must be (N, C) arrays with equal shapes, got {y_arr.shape}, {p_arr.shape}, {m_arr.shape}")
    n_rows, n_classes = y_arr.shape
    names = list(class_names)
    if len(names) != n_classes:
        raise ValueError(f"class_names has {len(names)} entries, expected {n_classes}")
    if np.any(~np.isfinite(p_arr)):
        raise ValueError("probabilities contain non-finite values")

    per_class: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        sel = m_arr[:, j]
        entries = int(sel.sum())
        yy = y_arr[sel, j]
        pp = p_arr[sel, j]
        pos = int(yy.sum())
        neg = int(entries - pos)
        defined = pos > 0 and neg > 0
        ap = average_precision(yy, pp) if defined else None
        f1 = f1_score_binary(yy, pp >= threshold) if defined else None
        per_class.append({
            "class": name,
            "entries": entries,
            "positive": pos,
            "negative": neg,
            "ap": ap,
            "f1": f1,
            "defined": bool(defined),
        })

    defined_names = [r["class"] for r in per_class if r["defined"]]
    if primary_classes is None:
        macro_list = defined_names
        undefined_macro: list[str] = []
    else:
        macro_list = []
        undefined_macro = []
        for c in primary_classes:
            if c not in names:
                raise ValueError(f"unknown primary class {c!r}")
            row = per_class[names.index(c)]
            if row["defined"]:
                macro_list.append(c)
            else:
                undefined_macro.append(c)

    macro_ap = float(np.mean([r["ap"] for r in per_class if r["class"] in macro_list])) if macro_list else None
    macro_f1 = float(np.mean([r["f1"] for r in per_class if r["class"] in macro_list])) if macro_list else None

    excluded = set(exclude_from_micro)
    pooled_mask = np.zeros_like(m_arr)
    for j, name in enumerate(names):
        if name not in excluded:
            pooled_mask[:, j] = m_arr[:, j]
    yy = y_arr[pooled_mask]
    pp = p_arr[pooled_mask]
    micro_pos = int(yy.sum())
    micro_neg = int(yy.size - micro_pos)
    micro_ap = average_precision(yy, pp) if (micro_pos > 0 and micro_neg > 0) else None
    micro_f1 = f1_score_binary(yy, pp >= threshold) if yy.size else None

    eps = 1e-12
    pc = np.clip(pp, eps, 1.0 - eps)
    if yy.size:
        bce = float(np.mean(-(yy.astype(np.float64) * np.log(pc) + (~yy).astype(np.float64) * np.log(1.0 - pc))))
        brier = float(np.mean((pp - yy.astype(np.float64)) ** 2))
    else:
        bce = None
        brier = None
    ece_rows = []
    ece = 0.0
    if yy.size:
        which = np.minimum((pp * bins).astype(np.int64), bins - 1)
        for b in range(bins):
            sel = which == b
            n = int(sel.sum())
            if n:
                conf = float(pp[sel].mean())
                freq = float(yy[sel].astype(np.float64).mean())
                ece += n / len(pp) * abs(conf - freq)
            else:
                conf = None
                freq = None
            ece_rows.append({"bin": b, "left": b / bins, "right": (b + 1) / bins, "count": n,
                             "mean_probability": conf, "positive_frequency": freq})

    return {
        "rows": int(n_rows),
        "classes": n_classes,
        "threshold": float(threshold),
        "macro_classes": macro_list,
        "undefined_primary_classes": undefined_macro,
        "macro_AP": macro_ap,
        "macro_F1": macro_f1,
        "micro_AP": micro_ap,
        "micro_F1": micro_f1,
        "micro_entries": int(pooled_mask.sum()),
        "micro_positive": micro_pos,
        "micro_negative": micro_neg,
        "BCE": bce,
        "Brier": brier,
        "ECE": float(ece) if yy.size else None,
        "ECE_bins": ece_rows,
        "per_class": per_class,
        "ranking_input": "probability/score",
        "f1_threshold": float(threshold),
    }
