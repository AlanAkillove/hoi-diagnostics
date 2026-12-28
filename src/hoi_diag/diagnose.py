"""End-to-end diagnosis orchestration: classification, coverage, ranking, metrics and tables."""

from __future__ import annotations

from typing import Any

import numpy as np

from .coverage import PROTOCOL_NAME as COVERAGE_PROTOCOL
from .coverage import fraction, compute_coverage
from .metrics import multilabel_report
from .ranking import PROTOCOL_NAME as RANKING_PROTOCOL
from .ranking import conditional_action_ranking
from .schema import GroundTruth, Predictions, Taxonomy
from .taxonomy import ERROR_TYPES, PROTOCOL_NAME as CLASSIFICATION_PROTOCOL, classify
from .version import __version__

TOOL_NAME = "hoi-diag"
LOW_SUPPORT_THRESHOLD = 10


def run_diagnosis(
    gt: GroundTruth,
    preds: Predictions,
    tax: Taxonomy,
    *,
    gt_context: str = "nonnull",
    top_cases: int = 5,
    note: str = "",
) -> dict[str, Any]:
    """Run the full diagnostic pipeline and return a JSON-serialisable result.

    The result has three top-level parts: ``summary`` (scalars, fractions and
    protocol descriptions), ``tables`` (row-oriented data for CSV export) and
    ``cases`` (typical error cases).
    """
    classification = classify(gt, preds, tax, gt_context=gt_context)
    coverage = compute_coverage(gt, preds, tax)
    ranking = conditional_action_ranking(gt, preds, tax)
    action_metrics = _conditional_action_metrics(preds, tax, ranking)

    per_image = _per_image_table(gt, preds, classification)
    per_object = _per_object_category_table(gt, tax, classification, coverage, ranking)
    per_action = _per_action_table(gt, tax, classification, ranking)
    cases = _build_cases(gt, preds, classification, coverage, top_cases)
    checks = list(classification.checks) + _cross_checks(classification, coverage, ranking, per_image)

    n_classified = classification.n_classified
    counts = classification.counts
    tp = counts["TP"]
    fp = n_classified - tp
    fn = len(classification.missed_gt_ids)
    n_gt_nonnull = classification.n_nonnull_gt
    images_with_gt = sum(1 for r in per_image if r["gt_nonnull"] > 0)
    images_with_tp = sum(1 for r in per_image if r["gt_nonnull"] > 0 and r["TP"] > 0)

    summary: dict[str, Any] = {
        "tool": {"name": TOOL_NAME, "version": __version__},
        "dataset": {
            "ground_truth_name": gt.name,
            "predictions_name": preds.name,
            "note": note,
            "images_total": len(per_image),
            "images_with_gt": sum(1 for r in per_image if r["gt_nonnull"] + r["gt_null"] > 0),
            "images_with_predictions": sum(1 for r in per_image if r["predictions_classified"] + r["predictions_null_excluded"] > 0),
            "gt_interactions_total": len(gt.records),
            "prediction_rows_total": len(preds.rows),
            "prediction_records_read": preds.n_records_read,
            "prediction_pairs": len(preds.pair_order),
            "image_sizes_available": bool(gt.images or preds.images),
        },
        "protocols": {
            "classification": {
                "name": CLASSIFICATION_PROTOCOL,
                "gt_context": gt_context,
                "iou_threshold": 0.5,
                "node_matching": "category-aware box nodes; human role category = human_category; "
                                 "object nodes keyed by predicted object category; cross-role matches "
                                 "through human_category are allowed for the box/association branches",
                "order": "predictions sorted by score descending (ties: input order); exact candidate "
                         "quality = min(human_iou, object_iou), ties -> earliest GT record; duplicate "
                         "never falls back to a lower-quality GT",
                "missed_gt": "non-null GT records without a TP; prediction denominators exclude missed GT",
            },
            "coverage": {
                "name": COVERAGE_PROTOCOL,
                "iou_threshold": 0.5,
                "note": "category-agnostic geometry for human/object/pair coverage; category equality "
                        "only for pair_category_correct; size bins need image width/height "
                        "(small < 1%, medium < 10%, large >= 10% of object GT box area / image area)",
            },
            "ranking": {
                "name": RANKING_PROTOCOL,
                "iou_threshold": 0.5,
                "representative_pair": "max min(IoU_h, IoU_o) among category-correct pairs (geometric choice only)",
                "tie_break": "taxonomy action order",
                "raw_all_rank": "requires pair-level raw_action_scores over all actions",
            },
            "bbox": "zero-based half-open [x1, y1, x2, y2] in image pixels",
            "null_action": tax.null_action,
            "human_category": tax.human_category,
            "caveats": [
                "coverage and conditional top-k are counting diagnostics, NOT detection mAP",
                "scores are ordering keys (not necessarily calibrated probabilities)",
                "dataset provenance, consumption and independence are the caller's responsibility",
            ],
        },
        "counts": {
            "gt_records_total": len(gt.records),
            "gt_records_nonnull": n_gt_nonnull,
            "gt_records_null": classification.n_null_gt,
            "predictions_total": len(preds.rows),
            "predictions_null_excluded": classification.n_null_excluded,
            "predictions_classified": n_classified,
            "missed_gt": fn,
        },
        "error_counts": {
            t: {"count": int(counts[t]), "share_of_classified": fraction(counts[t], n_classified)}
            for t in ERROR_TYPES
        },
        "detection_metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": fraction(tp, tp + fp, note="TP / classified non-null predictions"),
            "recall": fraction(tp, tp + fn, note="TP / non-null GT records"),
            "f1": fraction(2 * tp, 2 * tp + fp + fn, note="2*TP / (2*TP + FP + FN)"),
            "images_with_gt_nonnull": images_with_gt,
            "images_with_at_least_one_tp": images_with_tp,
            "image_fraction_with_tp": fraction(images_with_tp, images_with_gt,
                                               note="images with >=1 TP / images with non-null GT"),
            "definitions": {
                "TP": "prediction matches a free GT record on both boxes, object category and action",
                "FP": "any classified prediction that is not TP (all non-TP error types)",
                "FN": "non-null GT records without a TP (== missed_GT)",
            },
        },
        "coverage": {"summary": coverage["summary"], "by_size": coverage["by_size"],
                     "size_bins_available": coverage["size_bins_available"]},
        "conditional_ranking": ranking["summary"],
        "conditional_action_metrics": action_metrics,
        "conservation_checks": checks,
        "low_support_threshold": LOW_SUPPORT_THRESHOLD,
    }

    tables = {
        "predictions": classification.rows,
        "ground_truth": classification.gt_rows,
        "coverage_records": coverage["rows"],
        "ranking_records": ranking["rows"],
        "per_image": per_image,
        "per_object_category": per_object,
        "per_action": per_action,
    }
    return {"summary": summary, "tables": tables, "cases": cases}


# ---------------------------------------------------------------------------
# action metrics on conditional pairs
# ---------------------------------------------------------------------------

def _conditional_action_metrics(preds: Predictions, tax: Taxonomy, ranking: dict[str, Any]) -> dict[str, Any]:
    rows = ranking["rows"]
    nonnull_actions = [a for a in tax.actions if not tax.is_null(a)]
    if not rows:
        return {"applicable": False, "reason": "no category-correct pairwise candidates"}
    col = {a: i for i, a in enumerate(nonnull_actions)}
    n, c = len(rows), len(nonnull_actions)
    y = np.zeros((n, c), dtype=bool)
    mask = np.zeros((n, c), dtype=bool)
    probs = np.zeros((n, c), dtype=np.float64)
    out_of_range = False
    for i, r in enumerate(rows):
        key = (r["image_id"], tuple(r["representative_human_bbox"]), tuple(r["representative_object_bbox"]), r["object_category"])
        scores = preds.pair_scores.get(key, {})
        for a in tax.legal_for(r["object_category"]):
            if tax.is_null(a) or a not in scores:
                continue
            j = col[a]
            mask[i, j] = True
            probs[i, j] = scores[a]
            y[i, j] = a == r["action"]
            if not (0.0 <= probs[i, j] <= 1.0):
                out_of_range = True
    if out_of_range:
        return {"applicable": False,
                "reason": "pair action scores fall outside [0, 1]; probability-based multi-label metrics not applicable"}
    primary = [a for a in nonnull_actions if bool(y[:, col[a]].any())]
    report = multilabel_report(y, probs, mask, nonnull_actions, primary_classes=primary)
    report["protocol"] = "conditional_action_multilabel"
    report["description"] = (
        "multi-label action metrics on representative category-correct pairs: rows = GT records with a "
        "category-correct pair, columns = non-null actions legal for the GT object category; explicit "
        "mask; fixed macro classes = actions with >=1 positive; undefined classes excluded and reported"
    )
    report["applicable"] = True
    return report


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def _per_image_table(gt: GroundTruth, preds: Predictions, cls) -> list[dict[str, Any]]:
    order: list[str] = []
    for rec in gt.records:
        if rec.image_id not in order:
            order.append(rec.image_id)
    for row in preds.rows:
        if row.image_id not in order:
            order.append(row.image_id)
    for img in list(gt.images) + list(preds.images):
        if img not in order:
            order.append(img)
    agg: dict[str, dict[str, Any]] = {
        img: {"image_id": img, "gt_nonnull": 0, "gt_null": 0, "predictions_classified": 0,
              "predictions_null_excluded": 0, **{t: 0 for t in ERROR_TYPES}, "missed_gt": 0}
        for img in order
    }
    for r in cls.rows:
        a = agg[r["image_id"]]
        a[r["error_type"]] += 1
        a["predictions_classified"] += 1
    for row in preds.rows:
        if row.is_null:
            agg[row.image_id]["predictions_null_excluded"] += 1
    for g in cls.gt_rows:
        a = agg[g["image_id"]]
        if g["outcome"] == "null_excluded":
            a["gt_null"] += 1
        else:
            a["gt_nonnull"] += 1
            if g["outcome"] == "missed":
                a["missed_gt"] += 1
    out = []
    for img in order:
        a = agg[img]
        a["has_tp"] = a["TP"] > 0
        out.append(a)
    return out


def _per_object_category_table(gt, tax, cls, coverage, ranking) -> list[dict[str, Any]]:
    nonnull_cats = {r.object_category for r in gt.records if not tax.is_null(r.action)}
    cats_present = {r["object_category"] for r in cls.rows}
    order = [o for o in tax.objects if o in (nonnull_cats | cats_present)]
    cov_map = {r["ground_truth_id"]: r for r in coverage["rows"]}
    gt_outcome = {g["ground_truth_id"]: g for g in cls.gt_rows}
    rank_by_gt = {r["ground_truth_id"]: r for r in ranking["rows"]}
    out = []
    for c in order:
        gt_recs = [r for r in gt.records if r.object_category == c and not tax.is_null(r.action)]
        ids = [r.ground_truth_id for r in gt_recs]
        n = len(ids)
        tp_gt = sum(1 for i in ids if gt_outcome[i]["outcome"] == "TP")
        rr = [rank_by_gt[i] for i in ids if i in rank_by_gt]
        preds_c = [r for r in cls.rows if r["object_category"] == c]
        out.append({
            "object_category": c,
            "gt_records": n,
            "human_covered": sum(1 for i in ids if cov_map[i]["human_covered"]),
            "object_covered": sum(1 for i in ids if cov_map[i]["object_covered"]),
            "pair_geometry_covered": sum(1 for i in ids if cov_map[i]["pair_geometry_covered"]),
            "pair_category_correct": sum(1 for i in ids if cov_map[i]["pair_category_correct"]),
            "gt_with_tp": tp_gt,
            "missed_gt": n - tp_gt,
            "conditional_records": len(rr),
            "conditional_top1": sum(1 for r in rr if r["legal_rank"] is not None and r["legal_rank"] <= 1),
            "conditional_top3": sum(1 for r in rr if r["legal_rank"] is not None and r["legal_rank"] <= 3),
            "predictions": len(preds_c),
            "prediction_tp": sum(1 for r in preds_c if r["error_type"] == "TP"),
            "low_support": n < LOW_SUPPORT_THRESHOLD,
        })
    return out


def _per_action_table(gt, tax, cls, ranking) -> list[dict[str, Any]]:
    nonnull_actions = [a for a in tax.actions if not tax.is_null(a)]
    present = {r.action for r in gt.records if not tax.is_null(r.action)} | {r["action"] for r in cls.rows}
    order = [a for a in nonnull_actions if a in present]
    gt_outcome = {g["ground_truth_id"]: g for g in cls.gt_rows}
    rank_by_gt = {r["ground_truth_id"]: r for r in ranking["rows"]}
    out = []
    for a in order:
        gt_recs = [r for r in gt.records if r.action == a]
        ids = [r.ground_truth_id for r in gt_recs]
        rr = [rank_by_gt[i] for i in ids if i in rank_by_gt]
        preds_a = [r for r in cls.rows if r["action"] == a]
        out.append({
            "action": a,
            "gt_records": len(ids),
            "gt_with_tp": sum(1 for i in ids if gt_outcome[i]["outcome"] == "TP"),
            "gt_with_correct_pair": len(rr),
            "conditional_top1": sum(1 for r in rr if r["legal_rank"] is not None and r["legal_rank"] <= 1),
            "conditional_top3": sum(1 for r in rr if r["legal_rank"] is not None and r["legal_rank"] <= 3),
            "predictions": len(preds_a),
            "prediction_tp": sum(1 for r in preds_a if r["error_type"] == "TP"),
            "low_support": len(ids) < LOW_SUPPORT_THRESHOLD,
        })
    return out


def _cross_checks(cls, coverage, ranking, per_image) -> list[dict[str, Any]]:
    rows = coverage["rows"]
    nonnull = [r for r in rows if not r["is_null"]]
    cat_ok = sum(1 for r in nonnull if r["pair_category_correct"])
    checks = [
        {"id": "coverage_category_implies_geometry",
         "description": "pair_category_correct implies pair_geometry_covered for every GT record",
         "pass": all((not r["pair_category_correct"]) or r["pair_geometry_covered"] for r in rows),
         "detail": "per-record consistency"},
        {"id": "ranking_denominator_equals_category_correct",
         "description": "conditional ranking denominator equals the count of non-null GT records with a category-correct pair",
         "pass": ranking["summary"]["conditional_records"] == cat_ok,
         "detail": f"{ranking['summary']['conditional_records']} == {cat_ok}"},
        {"id": "per_image_predictions_sum",
         "description": "sum of per-image classified predictions equals classified predictions",
         "pass": sum(r["predictions_classified"] for r in per_image) == cls.n_classified,
         "detail": f"{sum(r['predictions_classified'] for r in per_image)} == {cls.n_classified}"},
        {"id": "per_image_gt_sum",
         "description": "sum of per-image non-null GT equals non-null GT records",
         "pass": sum(r["gt_nonnull"] for r in per_image) == cls.n_nonnull_gt,
         "detail": f"{sum(r['gt_nonnull'] for r in per_image)} == {cls.n_nonnull_gt}"},
    ]
    return checks


# ---------------------------------------------------------------------------
# typical cases
# ---------------------------------------------------------------------------

def _gt_dict(gt_map, gt_id: str) -> dict[str, Any] | None:
    rec = gt_map.get(gt_id)
    if rec is None:
        return None
    return {
        "ground_truth_id": rec.ground_truth_id,
        "human_bbox": list(rec.human_bbox),
        "object_bbox": list(rec.object_bbox),
        "object_category": rec.object_category,
        "action": rec.action,
    }


def _build_cases(gt: GroundTruth, preds: Predictions, cls, coverage, top_cases: int) -> dict[str, Any]:
    gt_map = {r.ground_truth_id: r for r in gt.records}
    pred_map = {p.prediction_id: p for p in preds.rows}
    by_type: dict[str, list[dict[str, Any]]] = {}
    for t in ERROR_TYPES:
        rows = [r for r in cls.rows if r["error_type"] == t]
        rows.sort(key=lambda r: (-r["score"], r["prediction_id"]))
        out = []
        for r in rows[:top_cases]:
            p = pred_map[r["prediction_id"]]
            related: list[str] = []
            if r.get("matched_ground_truth_id"):
                related.append(r["matched_ground_truth_id"])
            for key in ("subject_matched_gt_ids", "object_matched_gt_ids"):
                for gid in (r.get(key) or []):
                    if gid not in related:
                        related.append(gid)
            out.append({
                "error_type": t,
                "prediction_id": r["prediction_id"],
                "image_id": r["image_id"],
                "score": r["score"],
                "human_bbox": list(p.human_bbox),
                "object_bbox": list(p.object_bbox),
                "object_category": r["object_category"],
                "action": r["action"],
                "matched_ground_truth_id": r.get("matched_ground_truth_id"),
                "occupied_by_prediction_id": r.get("occupied_by_prediction_id"),
                "related_ground_truth": [_gt_dict(gt_map, g) for g in related if g in gt_map],
                "selection": "top score for this error type",
            })
        by_type[t] = out

    cov_map = {r["ground_truth_id"]: r for r in coverage["rows"]}
    missed = [g for g in cls.gt_rows if g["outcome"] == "missed"]
    missed.sort(key=lambda g: (not cov_map[g["ground_truth_id"]]["pair_category_correct"],
                               not cov_map[g["ground_truth_id"]]["pair_geometry_covered"],
                               -cov_map[g["ground_truth_id"]]["geometric_pairs"],
                               g["ground_truth_id"]))
    missed_cases = []
    for g in missed[:top_cases]:
        rec = gt_map[g["ground_truth_id"]]
        c = cov_map[g["ground_truth_id"]]
        missed_cases.append({
            "error_type": "missed_GT",
            "ground_truth_id": rec.ground_truth_id,
            "image_id": rec.image_id,
            "human_bbox": list(rec.human_bbox),
            "object_bbox": list(rec.object_bbox),
            "object_category": rec.object_category,
            "action": rec.action,
            "pair_category_correct": c["pair_category_correct"],
            "pair_geometry_covered": c["pair_geometry_covered"],
            "geometric_pairs": c["geometric_pairs"],
            "selection": "missed non-null GT, closest (category-correct pair first, then geometry-covered) first",
        })
    return {"by_error_type": by_type, "missed_gt": missed_cases, "top_cases_per_type": int(top_cases)}
