"""Per-image prediction-budget sensitivity analysis (protocol ``budget_sensitivity``).

Question: how do precision / recall / F1 and the error-type composition change
when only the top-K non-null predicted HOI triplets per image are kept?

* **K counts final non-null triplet predictions per image** (not proposals).
  Within each image the non-null predictions are sorted by descending ``score``
  (ties keep the input order) and truncated to the first K; ``ALL`` keeps
  everything.
* For every budget the full classification (``diag_hoi`` protocol) is
  **re-run from scratch** on the truncated set — labels are never sliced from
  the full run.  The retained rows are additionally compared against the ALL
  run as a prefix sanity check.
* ``tp_retention`` (TP(K) / TP(ALL)) and ``compression_ratio``
  (kept(K) / kept(ALL)) always use an internally computed ``ALL`` reference.
* Optional image-level paired bootstrap (fixed seed) gives percentile
  intervals for precision / recall / F1 / image coverage and paired
  differences against ALL.

Caveats (also embedded in the returned summary): K only controls the number
of retained *output* predictions — it does not speed up model inference; the
budget that maximises F1 is descriptive for the given data and is not a
validated deployment setting; none of these numbers is detection mAP.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .coverage import fraction
from .pipeline import to_native, write_json
from .schema import GroundTruth, Predictions, Taxonomy
from .taxonomy import ERROR_TYPES, classify

PROTOCOL_NAME = "budget_sensitivity"
DEFAULT_BUDGETS: tuple = (1, 2, 3, 5, 10, 20, 50, 100, "ALL")

BUDGET_DEFINITION = (
    "K = number of non-null predicted HOI triplets kept per image after sorting by score "
    "descending (ties: original input order); the diag_hoi classification is re-run on each "
    "truncated set from scratch (labels are never sliced from a full run); ALL keeps everything"
)
BUDGET_CAVEATS = (
    "K controls the number of retained output predictions only; it does not accelerate model inference",
    "the budget maximising F1 is a descriptive result for the given predictions, not a validated deployment setting",
    "TP / FP / FN come from the diag_hoi hard-prediction taxonomy; these are counting diagnostics, not detection mAP",
    "dataset provenance, consumption and independence are the caller's responsibility",
)


def parse_budgets(spec: str | Iterable[Any]) -> list:
    """Parse ``"1,2,5,ALL"`` (or an iterable) into a validated budget list."""
    if isinstance(spec, str):
        items: Iterable[Any] = [s.strip() for s in spec.split(",") if s.strip()]
    else:
        items = list(spec)
    out: list = []
    for item in items:
        if isinstance(item, str):
            if item.upper() == "ALL":
                val: Any = "ALL"
            else:
                try:
                    val = int(item)
                except ValueError:
                    raise ValueError(f"invalid budget {item!r}: expected a positive integer or 'ALL'") from None
        elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            val = int(item)
        else:
            raise ValueError(f"invalid budget {item!r}: expected a positive integer or 'ALL'")
        if val != "ALL" and val < 1:
            raise ValueError(f"invalid budget {item!r}: K must be >= 1")
        if val in out:
            raise ValueError(f"duplicate budget {val!r}")
        out.append(val)
    if not out:
        raise ValueError("at least one budget is required")
    return out


def _ci(values: np.ndarray) -> tuple[float | None, float | None]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return None, None
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _classify_budget(gt: GroundTruth, tax: Taxonomy, rows: list, name: str):
    preds = Predictions(rows=rows, pair_scores={}, raw_pair_scores={}, pair_order=[],
                        images={}, n_records_read=0, name=name)
    return classify(gt, preds, tax)


def _metrics_row(K, cls, n_gt_nonnull: int, images_with_gt: int, per_image_tp: dict,
                 kept_by_image: dict, image_ids: list, tp_all: int, kept_all: int) -> dict[str, Any]:
    counts = cls.counts
    kept = cls.n_classified
    tp = counts["TP"]
    fp = kept - tp
    fn = len(cls.missed_gt_ids)
    precision = tp / kept if kept else None
    recall = tp / n_gt_nonnull if n_gt_nonnull else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    images_with_tp = sum(1 for img in image_ids if per_image_tp.get(img, 0) > 0)
    row: dict[str, Any] = {
        "budget": K,
        "kept": kept,
        "images_with_kept_predictions": sum(1 for img in image_ids if kept_by_image.get(img, 0) > 0),
        "tp": tp, "fp": fp, "fn": fn, "gt_nonnull": n_gt_nonnull,
        "precision": precision, "recall": recall, "f1": f1,
        "images_with_gt_nonnull": images_with_gt,
        "images_with_at_least_one_tp": images_with_tp,
        "image_fraction_with_tp": (images_with_tp / images_with_gt) if images_with_gt else None,
        "tp_retention": (tp / tp_all) if tp_all else None,
        "compression_ratio": (kept / kept_all) if kept_all else None,
        "error_counts": {t: int(counts[t]) for t in ERROR_TYPES},
        "share_of_kept": {t: (counts[t] / kept if kept else None) for t in ERROR_TYPES},
        "share_of_fp": {t: ((counts[t] / fp) if (fp and t != "TP") else None) for t in ERROR_TYPES},
    }
    return row


def run_budget_analysis(
    gt: GroundTruth,
    preds: Predictions,
    tax: Taxonomy,
    budgets: Sequence = DEFAULT_BUDGETS,
    *,
    bootstrap: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the per-image budget sweep and return a JSON-serialisable summary."""
    budget_list = parse_budgets(budgets)
    if bootstrap < 0:
        raise ValueError("bootstrap must be >= 0")

    nonnull_rows = [r for r in preds.rows if not r.is_null]
    by_image: dict[str, list] = {}
    for r in nonnull_rows:
        by_image.setdefault(r.image_id, []).append(r)
    for img in by_image:
        by_image[img].sort(key=lambda r: (-r.score, r.order))

    image_ids = list(dict.fromkeys(
        [r.image_id for r in gt.records] + [r.image_id for r in preds.rows]
    ))
    gt_by_image: dict[str, int] = {}
    for rec in gt.records:
        if not tax.is_null(rec.action):
            gt_by_image[rec.image_id] = gt_by_image.get(rec.image_id, 0) + 1
    n_gt_nonnull = sum(gt_by_image.values())
    images_with_gt = sum(1 for img in image_ids if gt_by_image.get(img, 0) > 0)

    def run_for(K):
        rows: list = []
        for img in image_ids:
            r = by_image.get(img, [])
            rows.extend(r if K == "ALL" else r[:K])
        return _classify_budget(gt, tax, rows, name=f"budget-{K}")

    all_cls = run_for("ALL")
    all_label = {r["prediction_id"]: r["error_type"] for r in all_cls.rows}
    kept_all = all_cls.n_classified
    tp_all = all_cls.counts["TP"]
    all_row = None

    rng = np.random.default_rng(seed) if bootstrap else None
    boot_idx = rng.integers(0, len(image_ids), size=(bootstrap, len(image_ids))) if bootstrap and image_ids else None

    rows_out: list[dict[str, Any]] = []
    breakdown: list[dict[str, Any]] = []
    per_budget_arrays: dict[Any, dict[str, np.ndarray]] = {}

    for K in budget_list:
        cls = all_cls if K == "ALL" else run_for(K)
        per_image_kept: dict[str, int] = {}
        per_image_tp: dict[str, int] = {}
        prefix_mismatch = 0
        for r in cls.rows:
            per_image_kept[r["image_id"]] = per_image_kept.get(r["image_id"], 0) + 1
            if r["error_type"] == "TP":
                per_image_tp[r["image_id"]] = per_image_tp.get(r["image_id"], 0) + 1
            if all_label.get(r["prediction_id"]) != r["error_type"]:
                prefix_mismatch += 1
        row = _metrics_row(K, cls, n_gt_nonnull, images_with_gt, per_image_tp, per_image_kept,
                           image_ids, tp_all, kept_all)
        row["prefix_label_mismatches_vs_all"] = prefix_mismatch
        kept_arr = np.array([per_image_kept.get(img, 0) for img in image_ids], dtype=np.float64)
        tp_arr = np.array([per_image_tp.get(img, 0) for img in image_ids], dtype=np.float64)
        fn_arr = np.array([gt_by_image.get(img, 0) for img in image_ids], dtype=np.float64) - tp_arr
        has_tp_arr = (tp_arr > 0).astype(np.float64)
        per_budget_arrays[K] = dict(kept=kept_arr, tp=tp_arr, fn=fn_arr, has_tp=has_tp_arr)
        if bootstrap:
            b_kept = kept_arr[boot_idx].sum(axis=1)
            b_tp = tp_arr[boot_idx].sum(axis=1)
            b_fn = fn_arr[boot_idx].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                b_prec = np.where(b_kept > 0, b_tp / b_kept, np.nan)
                b_rec = (b_tp / n_gt_nonnull) if n_gt_nonnull else np.full(bootstrap, np.nan)
                denom_f1 = 2 * b_tp + (b_kept - b_tp) + b_fn
                b_f1 = np.where(denom_f1 > 0, 2 * b_tp / denom_f1, np.nan)
                b_cov = (has_tp_arr[boot_idx].sum(axis=1) / images_with_gt) if images_with_gt else np.full(bootstrap, np.nan)
            row["precision_ci_low"], row["precision_ci_high"] = _ci(b_prec)
            row["recall_ci_low"], row["recall_ci_high"] = _ci(b_rec)
            row["f1_ci_low"], row["f1_ci_high"] = _ci(b_f1)
            row["image_fraction_with_tp_ci_low"], row["image_fraction_with_tp_ci_high"] = _ci(b_cov)
        rows_out.append(row)
        if K == "ALL":
            all_row = row
        for t in ERROR_TYPES:
            kept = row["kept"]
            fp = row["fp"]
            breakdown.append({
                "budget": K, "unit": "non-null predicted interaction", "error_type": t,
                "count": row["error_counts"][t],
                "denominator_kept": kept,
                "share_of_kept": row["share_of_kept"][t],
                "denominator_fp": fp,
                "share_of_fp": row["share_of_fp"][t],
            })
        breakdown.append({
            "budget": K, "unit": "non-null GT record", "error_type": "missed_GT",
            "count": row["fn"], "denominator_kept": n_gt_nonnull,
            "share_of_kept": (row["fn"] / n_gt_nonnull) if n_gt_nonnull else None,
            "denominator_fp": n_gt_nonnull,
            "share_of_fp": (row["fn"] / n_gt_nonnull) if n_gt_nonnull else None,
        })

    # paired differences vs ALL (only when bootstrap ran and ALL is among the budgets)
    if bootstrap and all_row is not None:
        ref = per_budget_arrays["ALL"]
        r_kept = ref["kept"][boot_idx].sum(axis=1); r_tp = ref["tp"][boot_idx].sum(axis=1); r_fn = ref["fn"][boot_idx].sum(axis=1)
        for row in rows_out:
            cur = per_budget_arrays[row["budget"]]
            if row["budget"] == "ALL":
                row.update(delta_precision_vs_all=0.0, delta_precision_ci_low=0.0, delta_precision_ci_high=0.0,
                           delta_recall_vs_all=0.0, delta_recall_ci_low=0.0, delta_recall_ci_high=0.0,
                           delta_f1_vs_all=0.0, delta_f1_ci_low=0.0, delta_f1_ci_high=0.0)
                continue
            b_kept = cur["kept"][boot_idx].sum(axis=1); b_tp = cur["tp"][boot_idx].sum(axis=1); b_fn = cur["fn"][boot_idx].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                d_prec = b_tp / b_kept - r_tp / r_kept
                d_rec = (b_tp - r_tp) / n_gt_nonnull if n_gt_nonnull else np.full(bootstrap, np.nan)
                d_f1 = (2 * b_tp / (2 * b_tp + (b_kept - b_tp) + b_fn)
                        - 2 * r_tp / (2 * r_tp + (r_kept - r_tp) + r_fn))
            lo, hi = _ci(d_prec); row["delta_precision_vs_all"] = float(np.nanmean(d_prec)); row["delta_precision_ci_low"], row["delta_precision_ci_high"] = lo, hi
            lo, hi = _ci(d_rec); row["delta_recall_vs_all"] = float(np.nanmean(d_rec)); row["delta_recall_ci_low"], row["delta_recall_ci_high"] = lo, hi
            lo, hi = _ci(d_f1); row["delta_f1_vs_all"] = float(np.nanmean(d_f1)); row["delta_f1_ci_low"], row["delta_f1_ci_high"] = lo, hi

    if all_row is None:
        per_image_kept = {}
        per_image_tp = {}
        for r in all_cls.rows:
            per_image_kept[r["image_id"]] = per_image_kept.get(r["image_id"], 0) + 1
            if r["error_type"] == "TP":
                per_image_tp[r["image_id"]] = per_image_tp.get(r["image_id"], 0) + 1
        all_row = _metrics_row("ALL", all_cls, n_gt_nonnull, images_with_gt, per_image_tp, per_image_kept,
                               image_ids, tp_all, kept_all)
        all_row["prefix_label_mismatches_vs_all"] = 0

    summary = {
        "protocol": PROTOCOL_NAME,
        "budget_definition": BUDGET_DEFINITION,
        "caveats": list(BUDGET_CAVEATS),
        "counts": {
            "images": len(image_ids),
            "gt_nonnull": n_gt_nonnull,
            "images_with_gt_nonnull": images_with_gt,
            "predictions_nonnull_total": len(nonnull_rows),
        },
        "budgets": [str(K) for K in budget_list],
        "bootstrap": ({"resamples": int(bootstrap), "seed": int(seed), "unit": "image",
                       "interval": "2.5/97.5 percentiles", "paired_across_budgets": True}
                      if bootstrap else None),
        "prefix_check_mismatches_total": int(sum(r["prefix_label_mismatches_vs_all"] for r in rows_out)),
        "all_reference": all_row,
        "metrics": rows_out,
        "error_breakdown": breakdown,
    }
    return to_native(summary)


METRIC_COLUMNS = [
    "budget", "kept", "images_with_kept_predictions", "tp", "fp", "fn", "gt_nonnull",
    "precision", "precision_ci_low", "precision_ci_high",
    "recall", "recall_ci_low", "recall_ci_high",
    "f1", "f1_ci_low", "f1_ci_high",
    "images_with_gt_nonnull", "images_with_at_least_one_tp", "image_fraction_with_tp",
    "image_fraction_with_tp_ci_low", "image_fraction_with_tp_ci_high",
    "tp_retention", "compression_ratio",
    "delta_precision_vs_all", "delta_precision_ci_low", "delta_precision_ci_high",
    "delta_recall_vs_all", "delta_recall_ci_low", "delta_recall_ci_high",
    "delta_f1_vs_all", "delta_f1_ci_low", "delta_f1_ci_high",
    "prefix_label_mismatches_vs_all",
]
BREAKDOWN_COLUMNS = ["budget", "unit", "error_type", "count", "denominator_kept", "share_of_kept",
                     "denominator_fp", "share_of_fp"]


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def write_budget_outputs(output_dir: Path | str, result: dict[str, Any]) -> list[str]:
    """Write ``summary.json``, ``budget_metrics.csv`` and ``budget_error_breakdown.csv``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    write_json(out / "summary.json", result)
    paths.append(str(out / "summary.json"))
    for name, rows, cols in [
        ("budget_metrics.csv", result["metrics"], METRIC_COLUMNS),
        ("budget_error_breakdown.csv", result["error_breakdown"], BREAKDOWN_COLUMNS),
    ]:
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: _cell(r.get(c)) for c in cols})
        paths.append(str(out / name))
    return paths
