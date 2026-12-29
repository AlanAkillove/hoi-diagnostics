"""Self-contained HTML report renderer (no external assets, no JavaScript).

The report is built purely from files already written by the diagnosis run:
``summary.json``, ``cases.json``, the CSV tables and ``figures/*.png``.  All
images are embedded as base64 PNG data URIs so the HTML can be opened offline.
"""

from __future__ import annotations

import base64
import csv
import html
import json
from pathlib import Path
from typing import Any

ERROR_DESCRIPTIONS = {
    "TP": "boxes + category + action all match a free GT record",
    "human_box": "object box matches a GT node, human box does not",
    "object_box": "human box matches a GT node, object box does not (includes category errors)",
    "both_boxes": "neither box matches any GT node",
    "association": "both boxes match GT nodes, but not the same annotated interaction",
    "interaction": "both boxes match an annotated interaction, but the action is wrong",
    "duplicate": "same GT interaction was already claimed by a higher-scoring prediction",
}
ERROR_LABELS = {
    "TP": "TP (correct)", "human_box": "human_box", "object_box": "object_box",
    "both_boxes": "both_boxes", "association": "association", "interaction": "interaction",
    "duplicate": "duplicate",
}

CSS = """
:root { --bg:#f7f4ec; --surface:#fdfcf8; --ink:#19334a; --muted:#586c74; --line:#ded8c8; --card:#fdfcf8; --accent:#08766b; --vermilion:#cb5737; --warn:#9c4327; }
* { box-sizing: border-box; }
body { margin:0; color:var(--ink); background:var(--bg);
  font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans", sans-serif;
  line-height: 1.55; font-size: 15px; }
.wrap { max-width: 1040px; margin: 0 auto; padding: 32px 22px 60px; }
header.hero { border-bottom: 1px solid var(--line); padding-bottom: 18px; margin-bottom: 22px; }
.kicker { color: var(--accent); font-weight: 600; letter-spacing: .04em; text-transform: uppercase; font-size: 14px; }
h1 { margin: 6px 0 4px; font-size: 30px; letter-spacing: -0.01em; }
.sub { color: var(--muted); margin: 0; }
h2 { font-size: 24px; margin: 34px 0 10px; }
h3 { font-size: 15px; margin: 18px 0 8px; }
.cards { display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 18px 0 8px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }
.card .v { font-size: 28px; font-weight: 700; color: var(--ink); }
.card .k { font-size: 14px; color: var(--muted); margin-top: 2px; }
.card .d { font-size: 13px; color: var(--muted); }
.callout { border-left: 4px solid var(--accent); background: #edf4f1; padding: 10px 14px; border-radius: 6px; margin: 14px 0; font-size: 13.5px; }
.callout.warn { border-left-color: var(--vermilion); background: #f9eee8; }
figure { margin: 14px 0 22px; }
figure img { max-width: 100%; border: 1px solid var(--line); border-radius: 8px; background:var(--surface); }
figcaption { color: var(--muted); font-size: 12.5px; margin-top: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; margin: 8px 0 16px; background: var(--surface); border-radius: 6px; overflow: hidden; }
th, td { text-align: left; padding: 6px 9px; border-bottom: 1px solid var(--line); }
th { background: #efeae0; font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge { display:inline-block; font-size: 11px; padding: 1px 7px; border-radius: 999px; background:#ece7db; color:var(--muted); margin-left:6px; }
.badge.low { background:#f7e5dc; color: var(--warn); }
.grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(0, 1fr)); gap: 14px; }
.gallery { display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 8px; }
.gallery .case { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--surface); }
.gallery .case img { width: 100%; display:block; }
.gallery .case .cap { padding: 8px 10px; font-size: 12.5px; color: var(--muted); }
.gallery .case .cap b { color: var(--ink); }
.muted { color: var(--muted); font-size: 12.5px; }
footer { margin-top: 44px; border-top: 1px solid var(--line); padding-top: 14px; color: var(--muted); font-size: 14px; }
code { background:#efeae0; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }
nav { display:flex; flex-wrap:wrap; gap:8px 20px; margin:18px 0; }
a { color:var(--accent); font-weight:600; }
.findings { border-left:4px solid var(--vermilion); padding-left:18px; margin:24px 0; }
.findings h2 { margin:0; font-size:20px; }
.findings ul { margin:6px 0; padding-left:18px; }
.wrap { overflow-wrap:anywhere; }
.scroll { overflow-x:auto; }
.grid > div { min-width:0; }
table { overflow-wrap:normal; }
figure img { display:block; margin:auto; }
summary { cursor:pointer; }
@media(max-width:740px) {
  .wrap { padding:18px 14px; }
  .cards { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .gallery { grid-template-columns:1fr; }
  .card { padding:10px; }
  h1 { font-size:26px; }
  .card .v { font-size:24px; }
}
ul.caveats { margin: 6px 0 0 18px; padding: 0; font-size: 13px; color: var(--muted); }
"""


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.2f}%"


def _frac(f: dict[str, Any] | None) -> str:
    if not f:
        return "n/a"
    return f"{f['numerator']:,} / {f['denominator']:,} ({_pct(f.get('value'))})"


def _img_data_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _figure_block(run_dir: Path, name: str, title: str, caption: str) -> str:
    uri = _img_data_uri(run_dir / "figures" / f"{name}.png")
    if uri is None:
        return ""
    return (f'<figure><img alt="{_esc(title)}" src="{uri}">'
            f'<figcaption><b>{_esc(title)}.</b> {_esc(caption)}</figcaption></figure>')


def render_html(run_dir: Path | str, output_path: Path | str, title: str | None = None) -> Path:
    run_dir = Path(run_dir)
    output_path = Path(output_path)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cases_path = run_dir / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8")) if cases_path.exists() else {"by_error_type": {}, "missed_gt": []}

    ds = summary["dataset"]
    counts = summary["counts"]
    dm = summary["detection_metrics"]
    cov = summary["coverage"]["summary"]
    rk = summary["conditional_ranking"]
    page_title = title or f"HOI Diagnostics Report — {ds.get('ground_truth_name', 'dataset')}"

    cov_nz = cov.get("nonnull", {})
    top = rk["legal_top_k"]
    cards = [
        (f"{counts['predictions_classified']:,}", "Classified", f"{counts['predictions_null_excluded']:,} null excluded"),
        (f"{dm['tp']:,}", "True positives", "Matched GT"),
        (f"{dm['fp']:,}", "False positives", "Prediction side"),
        (f"{dm['fn']:,}", "Missed GT", "Ground-truth side"),
        (_pct(dm["precision"]["value"]), "Precision", "TP / classified"),
        (_pct(dm["recall"]["value"]), "Recall", "TP / non-null GT"),
        (_pct(dm["f1"]["value"]), "Micro F1", "2 TP / (2 TP + FP + FN)"),
        (_pct(top["top1"]["value"]), "Conditional Top-1", _frac(top["top1"])),
    ]
    findings = []
    if dm["fp"]:
        errors = {k: v["count"] for k, v in summary["error_counts"].items() if k != "TP"}
        largest = max(errors.values())
        for name, count in errors.items():
            if count == largest:
                findings.append(f"{name} accounts for {count:,} of {dm['fp']:,} false positives ({count / dm['fp']:.1%}).")
    elif counts["predictions_classified"]:
        findings.append("All classified predictions matched free ground-truth records.")
    else:
        findings.append("No non-null predictions were classified.")
    if counts["gt_records_nonnull"]:
        findings.append(f"Missed ground-truth interactions: {dm['fn']:,} of {counts['gt_records_nonnull']:,}.")
    if top["top3"]["applicable"]:
        findings.append(f"GT action in the top 3 on eligible records: {_frac(top['top3'])}.")
    findings_html = "".join(f"<li>{_esc(item)}</li>" for item in findings)
    sections = ["Overview", "Errors", "Coverage", "Confidence", "Categories", "Cases", "Protocol"]
    nav = "".join(f'<a href="#{name.lower()}">{name}</a>' for name in sections)
    cards_html = "".join(
        f'<div class="card"><div class="v">{v}</div><div class="k">{_esc(k)}</div><div class="d">{_esc(d)}</div></div>'
        for v, k, d in cards
    )

    # error counts table
    err_rows = []
    for t, item in summary["error_counts"].items():
        share = item["share_of_classified"]
        err_rows.append(
            f"<tr><td>{_esc(ERROR_LABELS.get(t, t))}</td><td class='num'>{item['count']:,}</td>"
            f"<td class='num'>{_pct(share['value'])}</td><td>{_esc(ERROR_DESCRIPTIONS.get(t, ''))}</td></tr>"
        )
    err_rows.append(
        f"<tr><td><b>missed_GT</b> <span class='badge'>GT-side</span></td><td class='num'>{counts['missed_gt']:,}</td>"
        f"<td class='num'>denominator {counts['gt_records_nonnull']:,} GT</td>"
        f"<td>non-null GT records that never received a TP (kept out of prediction denominators)</td></tr>"
    )
    err_table = ("<table><thead><tr><th>outcome</th><th class='num'>count</th><th class='num'>share</th>"
                 "<th>meaning</th></tr></thead><tbody>" + "".join(err_rows) + "</tbody></table>")

    # coverage table
    cov_rows = "".join(
        f"<tr><td>{_esc(label)}</td><td class='num'>{_frac(cov_nz.get(key))}</td></tr>"
        for key, label in [("human_covered", "human box"), ("object_covered", "object box"),
                           ("pair_geometry_covered", "pair geometry"), ("pair_category_correct", "pair + category correct")]
    )
    cov_table = ("<table><thead><tr><th>GT coverage (non-null GT records)</th><th class='num'>numerator / denominator</th>"
                 "</tr></thead><tbody>" + cov_rows + "</tbody></table>")

    # ranking table
    tk = rk["legal_top_k"]
    rank_rows = "".join(
        f"<tr><td>Top-{k}</td><td class='num'>{_frac(tk[f'top{k}'])}</td></tr>" for k in (1, 3, 5)
    )
    rank_rows += f"<tr><td>Top-1 (non-null action mask)</td><td class='num'>{_frac(rk.get('legal_nonnull_top1'))}</td></tr>"
    rank_rows += f"<tr><td>Top-1 raw all-actions (before legality mask)</td><td class='num'>{_frac(rk.get('raw_all_top1'))}</td></tr>"
    rank_rows += f"<tr><td>null action above GT action</td><td class='num'>{_frac(rk.get('null_above_gt'))}</td></tr>"
    rank_table = ("<table><thead><tr><th>conditional action ranking</th><th class='num'>numerator / denominator</th></tr></thead>"
                  "<tbody>" + rank_rows + "</tbody></table>")

    # per-category / per-action tables
    def small_table(rows: list[dict[str, str]], cols: list[tuple[str, str, str]], max_rows: int = 14) -> str:
        if not rows:
            return "<p class='muted'>no rows</p>"
        def sort_key(r):
            try:
                return -int(float(r.get(cols[0][0]) or 0))
            except ValueError:
                return 0
        rows = sorted(rows, key=sort_key)[:max_rows]
        head_cells = []
        for _c, label, k in cols:
            cls = " class='num'" if k == "num" else ""
            head_cells.append(f"<th{cls}>{_esc(label)}</th>")
        head = "".join(head_cells)
        body = []
        for r in rows:
            cells = []
            for c, _l, k in cols:
                v = r.get(c, "")
                cls = " class='num'" if k == "num" else ""
                if c == "low_support" and v == "true":
                    v = "<span class='badge low'>low support</span>"
                elif c == "low_support" and v == "false":
                    v = "<span class='badge'>ok</span>"
                elif k == "num":
                    try:
                        v = f"{int(float(v)):,}"
                    except ValueError:
                        pass
                cells.append(f"<td{cls}>{v}</td>")
            body.append("<tr>" + "".join(cells) + "</tr>")
        return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"

    per_obj = _read_csv(run_dir / "per_object_category.csv")
    per_act = _read_csv(run_dir / "per_action.csv")
    obj_table = small_table(per_obj, [
        ("object_category", "object category", ""), ("gt_records", "GT", "num"),
        ("human_covered", "human cov", "num"), ("object_covered", "object cov", "num"),
        ("pair_geometry_covered", "pair geom", "num"), ("pair_category_correct", "pair+cat", "num"),
        ("gt_with_tp", "GT w/ TP", "num"), ("missed_gt", "missed", "num"),
        ("predictions", "preds", "num"), ("low_support", "support", ""),
    ])
    act_table = small_table(per_act, [
        ("action", "action", ""), ("gt_records", "GT", "num"), ("gt_with_tp", "GT w/ TP", "num"),
        ("gt_with_correct_pair", "cond. rows", "num"), ("conditional_top1", "top-1", "num"),
        ("conditional_top3", "top-3", "num"), ("predictions", "preds", "num"),
        ("prediction_tp", "pred TP", "num"), ("low_support", "support", ""),
    ])

    # figure blocks
    fig_err = _figure_block(run_dir, "error_distribution", "Figure 1 — prediction-level error distribution",
                            "Seven mutually exclusive outcomes over classified non-null predictions; missed GT is GT-side.")
    fig_cov = _figure_block(run_dir, "coverage_overview", "Figure 2 — GT coverage analysis",
                            "Category-agnostic geometry for human/object/pair coverage; category equality only for the last bar.")
    fig_topk = _figure_block(run_dir, "conditional_topk", "Figure 3 — conditional action Top-k",
                             "Rank of the GT action inside the representative category-correct pair. Counting diagnostic, not detection mAP.")
    fig_conf = _figure_block(run_dir, "confidence_error_profile", "Figure 4 — high-confidence prediction errors",
                             "Error-type composition within confidence-rank strata (top scores first).")
    extra_blocks = [
        _figure_block(run_dir, "interaction_schematic", "Notation schematic",
                      "Human box (blue), object box (orange) and interaction line — synthetic vector illustration, not model output."),
        _figure_block(run_dir, "gt_vs_pred_scene1", "Synthetic GT vs prediction — scene 1",
                      "Left: ground truth. Right: top non-null predictions by score (display only, not an evaluation threshold)."),
        _figure_block(run_dir, "gt_vs_pred_scene2", "Synthetic GT vs prediction — scene 2",
                      "Illustrative example, img_05. Hold links only. The two drink predictions also swap cups. Hands extend beyond the original boxes."),
    ]
    extra_html = "".join(b for b in extra_blocks if b)
    extra_section = ""
    if extra_html:
        extra_section = extra_blocks[-1] + "<details><summary>Notation and additional scenes</summary>" + "".join(extra_blocks[:-1]) + "</details>"

    # cases gallery
    gallery_cards = []
    order = ["TP", "human_box", "object_box", "both_boxes", "association", "interaction", "duplicate"]
    case_meta: list[tuple[str, dict[str, Any]]] = []
    for t in order:
        lst = cases.get("by_error_type", {}).get(t, [])
        if lst:
            case_meta.append((t, lst[0]))
    if cases.get("missed_gt"):
        case_meta.append(("missed_GT", cases["missed_gt"][0]))
    for t, c in case_meta:
        fig_path = run_dir / "figures" / "cases" / f"case_{t}.png"
        uri = _img_data_uri(fig_path)
        if uri is None:
            continue
        if t == "missed_GT":
            cap = f"<b>missed_GT</b> · {_esc(c['image_id'])} · GT {_esc(c['object_category'])} / {_esc(c['action'])}"
        else:
            cap = (f"<b>{_esc(t)}</b> · {_esc(c['image_id'])} · {_esc(c['object_category'])} / {_esc(c['action'])} · "
                   f"score {c['score']:.2f}")
        gallery_cards.append(f'<div class="case"><img alt="case {_esc(t)}" src="{uri}"><div class="cap">{cap}</div></div>')
    gallery = f'<div class="gallery">{"".join(gallery_cards)}</div>' if gallery_cards else "<p class='muted'>no case figures</p>"

    note = ds.get("note", "")
    caveats = "".join(f"<li>{_esc(x)}</li>" for x in summary["protocols"].get("caveats", []))
    checks_ok = all(c["pass"] for c in summary.get("conservation_checks", []))
    checks_line = ("all conservation checks passed" if checks_ok else "SOME CONSERVATION CHECKS FAILED")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(page_title)}</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header id="overview" class="hero">
  <div class="kicker">HOI-Diagnostics · hoi-diag v{_esc(summary['tool']['version'])}</div>
  <h1>{_esc(title or 'HOI Diagnostics Report')}</h1>
  <p class="sub">dataset <b>{_esc(ds.get('ground_truth_name', ''))}</b> · {_esc(note)}</p>
  <p class="sub">{ds['images_total']:,} images · {counts['gt_records_total']:,} GT interactions
     ({counts['gt_records_nonnull']:,} non-null + {counts['gt_records_null']:,} null) ·
     {counts['predictions_total']:,} prediction rows ({counts['predictions_classified']:,} classified)</p>
</header>
<nav>{nav}</nav>

<div class="muted">{checks_line} · Counting diagnostics, not detection mAP.</div>
<details><summary>How to interpret the results</summary><div class="callout"> Coverage, conditional top-k and the error taxonomy are
<i>counting diagnostics</i> - they are not detection mAP and not an accuracy score. Scores are model
ordering keys, not calibrated probabilities. The error taxonomy uses the <code>{_esc(summary['protocols']['classification']['name'])}</code>
protocol (boxes: zero-based half-open xyxy, IoU &gt;= 0.5, category-aware GT box nodes, greedy score-ordered
matching, duplicates never fall back).</div></details>

<div class="cards">{cards_html}</div>
<section class="findings"><h2>Key findings</h2><ul>{findings_html}</ul></section>

<h2 id="errors">1 · Error distribution</h2>
{fig_err}
<div class="scroll" tabindex="0">{err_table}</div>

<h2 id="coverage">2 · Coverage and conditional ranking</h2>
<p>Category-correct coverage {_frac(cov_nz.get('pair_category_correct'))} · Images with a TP {_frac(dm['image_fraction_with_tp'])}</p>
{fig_cov}
<div class="scroll" tabindex="0">{cov_table}</div>
{fig_topk}
<div class="scroll" tabindex="0">{rank_table}</div>

<h2 id="confidence">3 · Confidence and error type</h2>
{fig_conf}

<h2 id="categories">4 · Per-category overview</h2>
<p class="muted">Low-support rows (fewer than {summary.get('low_support_threshold', 10)} GT records) are flagged;
raw counts are always shown next to any ratio.</p>
<div class="grid"><div><h3>By object category</h3><div class="scroll" tabindex="0">{obj_table}</div></div></div>
<div class="grid"><div><h3>By action category</h3><div class="scroll" tabindex="0">{act_table}</div></div></div>

<h2 id="cases">5 · Typical cases (synthetic canvas or local image; display only)</h2>
{extra_section}
{gallery}

<h2 id="protocol">6 · Protocol &amp; caveats</h2>
<ul class="caveats">{caveats}</ul>
<p class="muted">bbox convention: {_esc(summary['protocols']['bbox'])} · tie-break: {_esc(summary['protocols']['classification']['order'])}</p>

<footer>Generated by hoi-diag v{_esc(summary['tool']['version'])} · self-contained report (no external assets, no JavaScript) ·
figures are rendered from the computed statistics of this run.</footer>
</div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path
