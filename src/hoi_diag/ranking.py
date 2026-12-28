"""Conditional action ranking on category-correct pairs (protocol ``conditional_action_ranking``).

For every non-null GT record that has at least one *category-correct* predicted
pair (geometry ``IoU >= 0.5`` on both boxes and predicted object category equal
to the GT category), one representative pair is selected: the pair with the
largest ``min(IoU_h, IoU_o)`` (ties: earliest pair in input order - the
representative is chosen by geometry, never by score).  The rank of the GT
action is then computed inside that pair:

* ``legal_rank`` - rank among the pair's scored *legal* actions (including the
  null action when it is legal and scored; action-list order breaks rank ties);
* ``legal_nonnull_rank`` - same, excluding the null action;
* ``raw_all_rank`` - rank among *all* scored actions (requires pair-level
  ``raw_action_scores`` covering the full action set, e.g. pre-mask logits);
* ``null_above_gt`` - whether the null action outscores the GT action in the
  same score table used for ``raw_all_rank`` (or the legal scores if raw
  scores are absent).

A GT action that was never scored on the representative pair has rank ``None``
and counts as not being in any top-k.  These are counting diagnostics on a
consumed development subset; they are not detection AP.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .coverage import fraction
from .matching import box_iou
from .schema import GroundTruth, Predictions, Taxonomy

PROTOCOL_NAME = "conditional_action_ranking"
IOU_THRESHOLD = 0.5
TOP_K = (1, 3, 5)


def _rank(scores: dict[str, float], target: str, valid: list[str], tax: Taxonomy) -> int:
    tv = scores[target]
    ti = tax.action_index(target)
    higher = sum(1 for a in valid if scores[a] > tv)
    tie_before = sum(1 for a in valid if scores[a] == tv and tax.action_index(a) < ti)
    return 1 + higher + tie_before


def conditional_action_ranking(
    gt: GroundTruth,
    preds: Predictions,
    tax: Taxonomy,
    iou_threshold: float = IOU_THRESHOLD,
) -> dict[str, Any]:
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
        nonnull_idx = [j for j, r in enumerate(recs) if not tax.is_null(r.action)]
        if not nonnull_idx:
            continue
        keys = pair_by_image.get(image_id, [])
        if not keys:
            continue
        J = len(recs)
        GH = np.asarray([r.human_bbox for r in recs], dtype=np.float64)
        GO = np.asarray([r.object_bbox for r in recs], dtype=np.float64)
        GCAT = np.asarray([obj_idx[r.object_category] for r in recs], dtype=np.int64)
        PH = np.asarray([k[1] for k in keys], dtype=np.float64)
        PO = np.asarray([k[2] for k in keys], dtype=np.float64)
        PCAT = np.asarray([obj_idx[k[3]] for k in keys], dtype=np.int64)
        h_iou = box_iou(PH, GH)
        o_iou = box_iou(PO, GO)
        correct = (h_iou >= thr) & (o_iou >= thr) & (PCAT[:, None] == GCAT[None, :])

        for j in nonnull_idx:
            rec = recs[j]
            cc = np.flatnonzero(correct[:, j])
            if cc.size == 0:
                continue
            quality = np.minimum(h_iou[cc, j], o_iou[cc, j])
            p = int(cc[int(np.argmax(quality))])
            key = keys[p]
            scores = preds.pair_scores.get(key, {})
            legal_scored = [a for a in tax.legal_for(rec.object_category) if a in scores]
            nonnull_scored = [a for a in legal_scored if not tax.is_null(a)]
            raw = preds.raw_pair_scores.get(key)
            raw_valid = [a for a in tax.actions if raw and a in raw]

            gt_action = rec.action
            legal_rank = _rank(scores, gt_action, legal_scored, tax) if gt_action in scores else None
            nonnull_rank = _rank(scores, gt_action, nonnull_scored, tax) if gt_action in nonnull_scored else None
            raw_rank = _rank(raw, gt_action, raw_valid, tax) if (raw and gt_action in raw) else None

            null_above = None
            null_action = tax.null_action
            if null_action is not None:
                table = raw if (raw and null_action in raw and gt_action in raw) else scores
                if null_action in table and gt_action in table:
                    null_above = bool(table[null_action] > table[gt_action])
            top_legal = None
            if legal_scored:
                top_legal = max(legal_scored, key=lambda a: (scores[a], -tax.action_index(a)))

            rows.append({
                "ground_truth_id": rec.ground_truth_id,
                "image_id": image_id,
                "object_category": rec.object_category,
                "action": gt_action,
                "representative_human_bbox": list(key[1]),
                "representative_object_bbox": list(key[2]),
                "matching_pairs": int(cc.size),
                "max_min_iou": float(quality.max()),
                "legal_rank": legal_rank,
                "legal_nonnull_rank": nonnull_rank,
                "raw_all_rank": raw_rank,
                "null_above_gt": null_above,
                "top_predicted_legal_action": top_legal,
            })

    n = len(rows)
    top_k = {}
    for k in TOP_K:
        num = sum(1 for r in rows if r["legal_rank"] is not None and r["legal_rank"] <= k)
        top_k[f"top{k}"] = fraction(
            num, n,
            note=f"GT action within top-{k} among the representative pair's scored legal actions; unscored GT action counts as a miss",
        )
    nonnull_top1 = sum(1 for r in rows if r["legal_nonnull_rank"] == 1)
    raw_rows = [r for r in rows if r["raw_all_rank"] is not None]
    raw_top1 = sum(1 for r in raw_rows if r["raw_all_rank"] == 1)
    null_rows = [r for r in rows if r["null_above_gt"] is not None]
    null_above = sum(1 for r in null_rows if r["null_above_gt"])

    summary = {
        "conditional_records": n,
        "note": "denominator = non-null GT records that have at least one category-correct predicted pair",
        "legal_top_k": top_k,
        "legal_nonnull_top1": fraction(nonnull_top1, n, note="same ranking with the null action removed"),
        "raw_all_top1": fraction(
            raw_top1, len(raw_rows),
            note="requires pair-level raw_action_scores covering all actions; not applicable otherwise",
            applicable=len(raw_rows) > 0,
        ),
        "null_above_gt": fraction(
            null_above, len(null_rows),
            note="fit only when the null action is legal and scored on the representative pair",
            applicable=len(null_rows) > 0,
        ),
    }
    return {"protocol": PROTOCOL_NAME, "iou_threshold": thr, "rows": rows, "summary": summary}
