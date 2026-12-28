"""Command line interface for hoi-diag."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import visualization
from .budget import parse_budgets, run_budget_analysis, write_budget_outputs
from .pipeline import diagnose_to_directory
from .reporting import render_html
from .schema import load_ground_truth, load_predictions, load_taxonomy
from .synthetic import write_demo_dataset
from .version import __version__


def _print_summary(result: dict) -> None:
    s = result["summary"]
    counts = s["counts"]
    ec = {k: v["count"] for k, v in s["error_counts"].items()}
    cov = s["coverage"]["summary"].get("nonnull", {})
    rk = s["conditional_ranking"]
    chunk = {
        "classified_predictions": counts["predictions_classified"],
        "gt_nonnull": counts["gt_records_nonnull"],
        "error_counts": ec,
        "missed_gt": counts["missed_gt"],
        "pair_category_correct": cov.get("pair_category_correct"),
        "conditional_top1": rk["legal_top_k"]["top1"],
        "checks_all_pass": all(c["pass"] for c in s["conservation_checks"]),
    }
    print(json.dumps(chunk, ensure_ascii=False, indent=2))


def _demo_scene_comparisons(run_dir: Path, gt_path: Path, pred_path: Path, tax_path: Path) -> list[str]:
    """Render two synthetic GT-vs-prediction comparison panels for the demo."""
    from .schema import load_ground_truth
    tax = load_taxonomy(tax_path)
    gt = load_ground_truth(gt_path, tax)
    preds = load_predictions(pred_path, tax)
    made: list[str] = []
    scenes = ["img_01", "img_05"]
    for k, image_id in enumerate(scenes, start=1):
        if image_id == "img_05":
            # Original vector artwork for this fixed demo only, never user inputs.
            for ext in ("png", "svg"):
                asset = Path(__file__).with_name("art") / f"association.{ext}"
                target = run_dir / "figures" / f"gt_vs_pred_scene{k}.{ext}"
                shutil.copyfile(asset, target)
                made.append(str(target))
            continue
        info = gt.images.get(image_id)
        w, h = (info.width, info.height) if info else (640.0, 480.0)
        gt_entries = [{"human_bbox": list(r.human_bbox), "object_bbox": list(r.object_bbox),
                       "object_category": r.object_category, "action": r.action}
                      for r in gt.records if r.image_id == image_id and not tax.is_null(r.action)]
        rows = [r for r in preds.rows if r.image_id == image_id and not r.is_null]
        rows.sort(key=lambda r: (-r.score, r.order))
        pred_entries = [{"human_bbox": list(r.human_bbox), "object_bbox": list(r.object_bbox),
                         "object_category": r.object_category, "action": r.action, "score": r.score}
                        for r in rows[:3]]
        made += visualization.render_scene_comparison(
            gt_entries, pred_entries, w, h, run_dir / "figures" / f"gt_vs_pred_scene{k}",
            title=f"Synthetic scene {image_id}: GT vs top-{len(pred_entries)} non-null predictions (display only)",
        )
    return made


def cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.output)
    data_dir = out / "data"
    run_dir = out / "output"
    paths = write_demo_dataset(data_dir)
    info = diagnose_to_directory(
        paths["ground_truth"], paths["predictions"], paths["taxonomy"], run_dir,
        note="synthetic demo dataset (no external data, no photos)",
        report_title="HOI Diagnostics — synthetic demo report",
    )
    figdir = run_dir / "figures"
    visualization.plot_interaction_schematic(figdir / "interaction_schematic")
    _demo_scene_comparisons(run_dir, paths["ground_truth"], paths["predictions"], paths["taxonomy"])
    report_html = render_html(run_dir, out / "report.html", title="HOI Diagnostics — synthetic demo report")
    print(f"demo dataset: {data_dir}")
    print(f"diagnosis outputs: {run_dir}")
    print(f"report: {report_html}")
    _print_summary(info["result"])
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    output = Path(args.output)
    info = diagnose_to_directory(
        args.gt, args.pred, args.taxonomy, output,
        gt_context=args.gt_context,
        top_cases=args.top_cases,
        note=args.note or "",
        background_dirs=args.image_dir or None,
        make_figures_flag=not args.no_figures,
        make_report=not args.no_report,
    )
    print(f"outputs: {output}")
    if info["report"] is not None:
        print(f"report: {info['report']}")
    _print_summary(info["result"])
    return 0



def cmd_budget(args: argparse.Namespace) -> int:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tax = load_taxonomy(args.taxonomy)
    gt = load_ground_truth(args.gt, tax)
    preds = load_predictions(args.pred, tax)
    budgets = parse_budgets(args.budgets)
    result = run_budget_analysis(gt, preds, tax, budgets, bootstrap=args.bootstrap, seed=args.seed)
    write_budget_outputs(out, result)
    if not args.no_figures:
        figdir = out / "figures"
        visualization.plot_budget_curves(result["metrics"], figdir / "precision_recall_by_budget")
        visualization.plot_budget_error_composition(result["error_breakdown"], budgets,
                                                   figdir / "error_composition_by_budget", denominator="kept")
        visualization.plot_budget_error_composition(result["error_breakdown"], budgets,
                                                   figdir / "fp_composition_by_budget", denominator="fp")
    print(f"outputs: {out}")
    print(json.dumps({
        "budgets": result["budgets"],
        "gt_nonnull": result["counts"]["gt_nonnull"],
        "rows": [{"K": m["budget"], "kept": m["kept"], "tp": m["tp"],
                  "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}
                 for m in result["metrics"]],
    }, ensure_ascii=False, indent=1))
    return 0

def cmd_report(args: argparse.Namespace) -> int:
    out = render_html(Path(args.input), Path(args.output), title=args.title)
    print(f"report written: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hoi-diag",
        description="HOI-Diagnostics: error taxonomy, coverage, conditional ranking and reports for HOI predictions.",
    )
    p.add_argument("--version", action="version", version=f"hoi-diag {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="run the self-contained synthetic demo end to end")
    d.add_argument("--output", default="demo_output", help="directory for demo data, outputs and report")
    d.set_defaults(func=cmd_demo)

    g = sub.add_parser("diagnose", help="diagnose predictions against ground truth")
    g.add_argument("--gt", required=True, help="ground-truth JSON / JSONL file")
    g.add_argument("--pred", required=True, help="predictions JSON / JSONL file")
    g.add_argument("--taxonomy", required=True, help="taxonomy JSON file")
    g.add_argument("--output", required=True, help="output directory")
    g.add_argument("--gt-context", choices=["nonnull", "all"], default="nonnull",
                   help="GT box-node context for classification (default: nonnull records only)")
    g.add_argument("--top-cases", type=int, default=5, help="number of typical cases exported per error type")
    g.add_argument("--note", default="", help="free-text provenance note stored in the report")
    g.add_argument("--image-dir", action="append", default=[],
                   help="optional directory with local images for case figures (may be repeated)")
    g.add_argument("--no-figures", action="store_true", help="skip figure generation")
    g.add_argument("--no-report", action="store_true", help="skip HTML report generation")
    g.set_defaults(func=cmd_diagnose)

    b = sub.add_parser("budget", help="per-image prediction budget sensitivity (Top-K non-null triplet predictions)")
    b.add_argument("--gt", required=True, help="ground-truth JSON / JSONL file")
    b.add_argument("--pred", required=True, help="predictions JSON / JSONL file")
    b.add_argument("--taxonomy", required=True, help="taxonomy JSON file")
    b.add_argument("--output", required=True, help="output directory")
    b.add_argument("--budgets", default="1,2,3,5,10,20,50,100,ALL",
                   help="comma-separated K values and/or ALL (default: 1,2,3,5,10,20,50,100,ALL)")
    b.add_argument("--bootstrap", type=int, default=0, help="image-level paired bootstrap resamples (0 = off)")
    b.add_argument("--seed", type=int, default=0, help="bootstrap random seed")
    b.add_argument("--no-figures", action="store_true", help="skip figure generation")
    b.set_defaults(func=cmd_budget)

    r = sub.add_parser("report", help="(re)render the HTML report from a diagnosis output directory")
    r.add_argument("--input", required=True, help="diagnosis output directory (contains summary.json, figures/)")
    r.add_argument("--output", required=True, help="path of the HTML report to write")
    r.add_argument("--title", default=None, help="optional report title")
    r.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
