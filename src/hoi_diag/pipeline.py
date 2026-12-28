"""Glue: run the diagnosis pipeline, write JSON/CSV/figures/HTML outputs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import visualization
from .diagnose import run_diagnosis
from .reporting import render_html
from .schema import GroundTruth, Predictions, Taxonomy, load_ground_truth, load_predictions, load_taxonomy
from .taxonomy import ERROR_TYPES

CSV_COLUMNS: dict[str, list[str]] = {
    "predictions": ["prediction_id", "image_id", "error_type", "score", "object_category", "action",
                    "matched_ground_truth_id", "occupied_by_prediction_id", "quality",
                    "subject_matched_gt_ids", "object_matched_gt_ids"],
    "ground_truth": ["ground_truth_id", "image_id", "object_category", "action", "outcome",
                     "matched_by_prediction_id"],
    "coverage_records": ["ground_truth_id", "image_id", "object_category", "action", "is_null", "size_bin",
                         "human_covered", "object_covered", "pair_geometry_covered", "pair_category_correct",
                         "geometric_pairs", "category_correct_pairs"],
    "ranking_records": ["ground_truth_id", "image_id", "object_category", "action", "matching_pairs",
                        "max_min_iou", "legal_rank", "legal_nonnull_rank", "raw_all_rank", "null_above_gt",
                        "top_predicted_legal_action"],
    "per_image": ["image_id", "gt_nonnull", "gt_null", "predictions_classified", "predictions_null_excluded"]
                 + list(ERROR_TYPES) + ["missed_gt", "has_tp"],
    "per_object_category": ["object_category", "gt_records", "human_covered", "object_covered",
                            "pair_geometry_covered", "pair_category_correct", "gt_with_tp", "missed_gt",
                            "conditional_records", "conditional_top1", "conditional_top3", "predictions",
                            "prediction_tp", "low_support"],
    "per_action": ["action", "gt_records", "gt_with_tp", "gt_with_correct_pair", "conditional_top1",
                   "conditional_top3", "predictions", "prediction_tp", "low_support"],
}


def to_native(obj: Any) -> Any:
    """Recursively convert numpy types to plain Python for JSON serialisation."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_native(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv_cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "true" if bool(v) else "false"
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(to_native(v), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(float(v)) else repr(float(v))
    return str(v)


def write_table(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _csv_cell(row.get(c)) for c in columns})


def write_run_tables(output_dir: Path | str, result: dict[str, Any]) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    write_json(out / "summary.json", result["summary"])
    paths.append(str(out / "summary.json"))
    write_json(out / "cases.json", result["cases"])
    paths.append(str(out / "cases.json"))
    act = result["summary"].get("conditional_action_metrics")
    if isinstance(act, dict) and act.get("applicable"):
        write_json(out / "action_metrics.json", act)
        paths.append(str(out / "action_metrics.json"))
    for table, columns in CSV_COLUMNS.items():
        rows = result["tables"].get(table, [])
        write_table(out / f"{table}.csv", rows, columns)
        paths.append(str(out / f"{table}.csv"))
    return paths


def _scene_geometry(image_id: str, gt: GroundTruth, preds: Predictions,
                    background_dirs: Iterable[str | Path] | None) -> tuple[float, float, str | None]:
    background = None
    for d in (background_dirs or []):
        for candidate in (Path(d) / image_id, Path(d) / f"{image_id}.jpg", Path(d) / f"{image_id}.png"):
            if candidate.is_file():
                background = str(candidate)
                break
        if background:
            break
    if background:
        from PIL import Image
        with Image.open(background) as im:
            return float(im.width), float(im.height), background
    info = gt.images.get(image_id) or preds.images.get(image_id)
    if info is not None:
        return float(info.width), float(info.height), None
    return 640.0, 480.0, None


def make_figures(output_dir: Path | str, result: dict[str, Any], gt: GroundTruth, preds: Predictions,
                 background_dirs: Iterable[str | Path] | None = None) -> list[str]:
    out = Path(output_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    s = result["summary"]
    made += visualization.plot_error_distribution(s, out / "error_distribution")
    made += visualization.plot_coverage(s["coverage"]["summary"], s["coverage"]["by_size"], out / "coverage_overview")
    made += visualization.plot_conditional_topk(s["conditional_ranking"], out / "conditional_topk")
    made += visualization.plot_confidence_error_profile(result["tables"]["predictions"], out / "confidence_error_profile")

    cases = result["cases"]
    case_dir = out / "cases"
    for t in ERROR_TYPES:
        lst = cases["by_error_type"].get(t) or []
        if not lst:
            continue
        c = lst[0]
        if t == "duplicate":
            owner = next((p for p in preds.rows if p.prediction_id == c["occupied_by_prediction_id"]), None)
            if owner:
                c = dict(c, owner=owner)
        w, h, bg = _scene_geometry(c["image_id"], gt, preds, background_dirs)
        made += visualization.render_prediction_case(c, case_dir / f"case_{t}", w, h,
                                                     background_image=bg, glyphs=bg is None)
    if cases.get("missed_gt"):
        c = cases["missed_gt"][0]
        w, h, bg = _scene_geometry(c["image_id"], gt, preds, background_dirs)
        made += visualization.render_prediction_case(c, case_dir / "case_missed_GT", w, h,
                                                     background_image=bg, glyphs=bg is None)
    return made


def diagnose_to_directory(
    gt_source: Any,
    pred_source: Any,
    taxonomy_source: Any,
    output_dir: Path | str,
    *,
    gt_context: str = "nonnull",
    top_cases: int = 5,
    note: str = "",
    background_dirs: Iterable[str | Path] | None = None,
    make_figures_flag: bool = True,
    make_report: bool = True,
    report_path: Path | str | None = None,
    report_title: str | None = None,
) -> dict[str, Any]:
    """Load inputs, run the diagnosis and write the full output directory."""
    tax = load_taxonomy(taxonomy_source)
    gt = load_ground_truth(gt_source, tax)
    preds = load_predictions(pred_source, tax)
    result = run_diagnosis(gt, preds, tax, gt_context=gt_context, top_cases=top_cases, note=note)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_run_tables(out, result)
    if make_figures_flag:
        make_figures(out, result, gt, preds, background_dirs)
    report = None
    if make_report:
        target = Path(report_path) if report_path else out / "report.html"
        report = render_html(out, target, title=report_title)
    return {"result": result, "output_dir": out, "report": report, "gt": gt, "preds": preds, "taxonomy": tax}
