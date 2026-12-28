"""GT coverage diagnostics (protocol ``geometric_coverage``).

Coverage answers a question that is *not* the error taxonomy: for every GT
interaction record, is there at least one predicted box pair that (a) locates
the human box, (b) locates the object box, (c) locates both (pure geometry,
category-agnostic IoU ``>= 0.5``), and (d) has the right object category?

All numerators are paired with explicit denominators.  Size bins
(``small < 1%``, ``medium < 10%``, ``large >= 10%`` of the object GT box area
relative to the image area) are reported only when image sizes are known.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .matching import box_iou
from .schema import GroundTruth, Predictions, Taxonomy

PROTOCOL_NAME = "geometric_coverage"
IOU_THRESHOLD = 0.5
SIZE_BINS = ("small", "medium", "large")
COVERAGE_METRICS = ("human_covered", "object_covered", "pair_geometry_covered", "pair_category_correct")


def fraction(numerator: int, denominator: int, note: str | None = None, applicable: bool = True) -> dict[str, Any]:
    """Numerator/denominator/value container used for every reported ratio."""
    out: dict[str, Any] = {
        "numerator": int(numerator),
        "denominator": int(denominator),
        "value": (float(numerator) / float(denominator)) if denominator else None,
        "applicable": bool(applicable and denominator > 0),
    }
    if note:
        out["note"] = note
    return out


def _size_bin(area_ratio: float) -> str:
    if area_ratio < 0.01:
        return "small"
    if area_ratio < 0.10:
        return "medium"
    return "large"


def compute_coverage(
    gt: GroundTruth,
    preds: Predictions,
    tax: Taxonomy,
    iou_threshold: float = IOU_THRESHOLD,
) -> dict[str, Any]:
    """Per-GT-record coverage rows plus summary tables."""
    thr = float(iou_threshold)
    obj_idx = {o: i for i, o in enumerate(tax.objects)}
    pair_by_image: dict[str, list[tuple]] = {}
    for key in preds.pair_order:
        pair_by_image.setdefault(key[0], []).append(key)
    gt_by_image: dict[str, list] = {}
    for rec in gt.records:
        gt_by_image.setdefault(rec.image_id, []).append(rec)

    rows: list[dict[str, Any]] = []
    for image_id, recs in gt_by_image.items():
        keys = pair_by_image.get(image_id, [])
        J = len(recs)
        GH = np.asarray([r.human_bbox for r in recs], dtype=np.float64)
        GO = np.asarray([r.object_bbox for r in recs], dtype=np.float64)
        GCAT = np.asarray([obj_idx[r.object_category] for r in recs], dtype=np.int64)
        if keys:
            PH = np.asarray([k[1] for k in keys], dtype=np.float64)
            PO = np.asarray([k[2] for k in keys], dtype=np.float64)
            PCAT = np.asarray([obj_idx[k[3]] for k in keys], dtype=np.int64)
            h_iou = box_iou(PH, GH)
            o_iou = box_iou(PO, GO)
            hm = h_iou >= thr
            om = o_iou >= thr
            geom = hm & om
            cat = geom & (PCAT[:, None] == GCAT[None, :])
        else:
            hm = np.zeros((0, J), dtype=bool)
            om = np.zeros((0, J), dtype=bool)
            geom = np.zeros((0, J), dtype=bool)
            cat = np.zeros((0, J), dtype=bool)
        size_info = gt.images.get(image_id) or preds.images.get(image_id)
        for j, rec in enumerate(recs):
            size_bin = None
            if size_info is not None:
                obj_area = (rec.object_bbox[2] - rec.object_bbox[0]) * (rec.object_bbox[3] - rec.object_bbox[1])
                size_bin = _size_bin(obj_area / (size_info.width * size_info.height))
            rows.append({
                "ground_truth_id": rec.ground_truth_id,
                "image_id": image_id,
                "object_category": rec.object_category,
                "action": rec.action,
                "is_null": bool(tax.is_null(rec.action)),
                "size_bin": size_bin,
                "human_covered": bool(hm[:, j].any()) if keys else False,
                "object_covered": bool(om[:, j].any()) if keys else False,
                "pair_geometry_covered": bool(geom[:, j].any()) if keys else False,
                "pair_category_correct": bool(cat[:, j].any()) if keys else False,
                "geometric_pairs": int(geom[:, j].sum()) if keys else 0,
                "category_correct_pairs": int(cat[:, j].sum()) if keys else 0,
            })

    def summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        out = {}
        notes = {
            "human_covered": "any predicted pair whose human box has IoU >= threshold with the GT human box",
            "object_covered": "any predicted pair whose object box has IoU >= threshold with the GT object box (category-agnostic)",
            "pair_geometry_covered": "any predicted pair with both boxes matching geometrically",
            "pair_category_correct": "any geometrically matching pair whose predicted object category equals the GT category",
        }
        for m in COVERAGE_METRICS:
            n = sum(1 for r in subset if r[m])
            out[m] = fraction(n, len(subset), note=notes[m])
        out["records"] = len(subset)
        out["records_without_any_box_cover"] = sum(
            1 for r in subset if not (r["human_covered"] or r["object_covered"] or r["pair_geometry_covered"])
        )
        return out

    scopes: dict[str, list[dict[str, Any]]] = {
        "nonnull": [r for r in rows if not r["is_null"]],
        "all": rows,
    }
    null_rows = [r for r in rows if r["is_null"]]
    if null_rows:
        scopes["null"] = null_rows

    summary = {scope: summarize(subset) for scope, subset in scopes.items()}
    by_size: list[dict[str, Any]] = []
    for scope in ("nonnull", "all"):
        for b in SIZE_BINS:
            subset = [r for r in scopes[scope] if r["size_bin"] == b]
            if not subset:
                continue
            entry = {"scope": scope, "size_bin": b, **summarize(subset)}
            by_size.append(entry)

    return {
        "protocol": PROTOCOL_NAME,
        "iou_threshold": thr,
        "rows": rows,
        "summary": summary,
        "by_size": by_size,
        "size_bins_available": any(r["size_bin"] is not None for r in rows),
    }
