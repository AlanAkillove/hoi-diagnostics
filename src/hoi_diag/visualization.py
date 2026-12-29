"""Figures for HOI diagnostics.

All figures are produced from computed statistics only (no hard-coded result
values) with a single visual system: the same error-type palette everywhere,
DejaVu Sans text, light grid, both PNG (170 dpi) and SVG output.

Synthetic scenes are drawn on a plain canvas with simple vector glyphs for
the object categories (no photographic data is used or required); real-image
reports can pass an existing ``background_image`` path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Rectangle  # noqa: E402

from .coverage import fraction  # noqa: E402
from .taxonomy import ERROR_TYPES  # noqa: E402

# ---------------------------------------------------------------------------
# visual system
# ---------------------------------------------------------------------------
ERROR_COLORS = {
    "TP": "#08766b",
    "human_box": "#2d5f7c",
    "object_box": "#c98832",
    "both_boxes": "#5c6d75",
    "association": "#cb5737",
    "interaction": "#9e3b2e",
    "duplicate": "#8c7456",
}
ERROR_LABELS = {
    "TP": "TP (correct)",
    "human_box": "human_box",
    "object_box": "object_box",
    "both_boxes": "both_boxes",
    "association": "association",
    "interaction": "interaction",
    "duplicate": "duplicate",
}
HUMAN = "#2d5f7c"
OBJECT = "#c98832"
GT = "#08766b"
INK = "#19334a"
MUTED = "#586c74"
GRID = "#e5dfd0"
CANVAS = "#fdfcf8"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.edgecolor": "#b5ae9e",
        "axes.facecolor": CANVAS,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": CANVAS,
        "savefig.facecolor": CANVAS,
        "svg.fonttype": "path",
    })


def _save(fig, base: Path | str) -> list[str]:
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    png = base.with_suffix(".png")
    svg = base.with_suffix(".svg")
    fig.savefig(png, dpi=170, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return [str(png), str(svg)]


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def _frac_text(f: dict[str, Any]) -> str:
    if not f.get("applicable", True) or f.get("value") is None:
        return f"{f['numerator']} / {f['denominator']} (n/a)"
    return f"{f['numerator']} / {f['denominator']} ({_pct(f['value'])})"


# ---------------------------------------------------------------------------
# statistical figures
# ---------------------------------------------------------------------------
def plot_error_distribution(summary: dict[str, Any], out_base: Path | str) -> list[str]:
    apply_style()
    ec = summary["error_counts"]
    counts = [ec[t]["count"] for t in ERROR_TYPES]
    n = summary["counts"]["predictions_classified"]
    order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))[::-1]
    labels = [ERROR_LABELS[ERROR_TYPES[i]] for i in order]
    vals = [counts[i] for i in order]
    cols = [ERROR_COLORS[ERROR_TYPES[i]] for i in order]

    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout="constrained")
    y = np.arange(len(order))
    ax.barh(y, vals, color=cols, height=0.68)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(vals) * 1.49 if max(vals) > 0 else 1)
    for yi, v in zip(y, vals):
        share = (v / n) if n else None
        ax.text(v + max(vals) * 0.012, yi, f"{v:,}  ({_pct(share)})", va="center", fontsize=10, color=INK)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel(f"Classified non-null predictions (n = {n:,})")
    ax.set_title("Prediction-level error distribution")
    missed = summary["counts"]["missed_gt"]
    n_gt = summary["counts"]["gt_records_nonnull"]
    ax.text(0.995, -0.2,
            f"GT-side: missed_GT = {missed} / {n_gt} non-null GT records (kept out of prediction denominators)",
            transform=ax.transAxes, ha="right", fontsize=7.5, color=MUTED)
    return _save(fig, out_base)


def plot_coverage(coverage_summary: dict[str, Any], by_size: Sequence[dict[str, Any]], out_base: Path | str) -> list[str]:
    apply_style()
    nz = coverage_summary["nonnull"]
    metrics = ["human_covered", "object_covered", "pair_geometry_covered", "pair_category_correct"]
    labels = ["human box", "object box", "pair geometry", "pair + category"]
    vals = [nz[m]["value"] or 0.0 for m in metrics]
    fracs = [nz[m] for m in metrics]
    size_rows = [r for r in by_size if r["scope"] == "nonnull"]
    two_panel = bool(size_rows)
    fig, axes = plt.subplots(1, 2 if two_panel else 1, figsize=(10.8 if two_panel else 6.4, 3.5), layout="constrained", squeeze=False)
    ax = axes[0][0]
    y = np.arange(len(metrics))[::-1]
    colors = [HUMAN, OBJECT, "#4e898e", GT]
    ax.barh(y, [100 * v for v in vals], color=colors, height=0.64)
    ax.set_yticks(y, labels)
    top = max([100 * v for v in vals] + [1.0])
    ax.set_xlim(0, top * 1.40)
    for yi, v, f in zip(y, vals, fracs):
        ax.text(100 * v + 2.0, yi, _frac_text(f), va="center", fontsize=8)
    ax.set_xlabel("GT coverage (%)   |   denominator = non-null GT records")
    ax.set_title("GT coverage (geometric, category-agnostic except last bar)")
    if two_panel:
        ax2 = axes[0][1]
        b_labels = [r["size_bin"] for r in size_rows]
        b_vals = [100 * (r["pair_category_correct"]["value"] or 0.0) for r in size_rows]
        x = np.arange(len(b_labels))
        ax2.bar(x, b_vals, color=GT, width=0.6)
        for xi, r in zip(x, size_rows):
            ax2.text(xi, b_vals[xi] + 2.0, _frac_text(r["pair_category_correct"]).split(" (")[0],
                     ha="center", fontsize=7.8)
        ax2.set_xticks(x, [f"{b}\n(area)" for b in b_labels])
        ax2.set_ylim(0, 118)
        ax2.set_ylabel("% of non-null GT in bin")
        ax2.set_title("Pair + category-correct coverage by object-box size")
    return _save(fig, out_base)


def plot_conditional_topk(ranking_summary: dict[str, Any], out_base: Path | str) -> list[str]:
    apply_style()
    n = ranking_summary["conditional_records"]
    tk = ranking_summary["legal_top_k"]
    labels = ["Top-1", "Top-3", "Top-5"]
    vals = [(tk[f"top{k}"]["value"] or 0.0) for k in (1, 3, 5)]
    fracs = [tk[f"top{k}"] for k in (1, 3, 5)]
    bars = list(zip(labels, vals, fracs, ["#08766b", "#4d9b88", "#9ac6b6"]))
    raw = ranking_summary["raw_all_top1"]
    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    x = np.arange(len(bars))
    ax.bar(x, [100 * b[1] for b in bars], color=[b[3] for b in bars], width=0.62)
    for xi, (_l, v, f, _c) in zip(x, bars):
        ax.text(xi, 100 * v + 2.0, _frac_text(f).split(" (")[0], ha="center", fontsize=8.2)
    ax.set_xticks(x, [b[0] for b in bars])
    ax.set_ylim(0, 120)
    ax.set_ylabel("% of category-correct GT records")
    ax.set_title("Conditional action ranking (GT action within top-k of the representative pair)")
    sub = f"denominator: {n} non-null GT records with a category-correct pair.  Counting diagnostic - NOT detection mAP."
    if raw.get("applicable"):
        sub += f"\nraw all-action top-1 (before legality mask, requires raw scores): {_frac_text(raw)}"
    ax.text(0.0, -0.2, sub, transform=ax.transAxes, fontsize=7.4, color=MUTED, va="top")
    return _save(fig, out_base)


def _confidence_bin_edges(n: int) -> tuple[list[float], list[str]]:
    if n >= 400:
        return [0.01, 0.05, 0.10, 0.25, 0.50, 1.0], ["top 1%", "1-5%", "5-10%", "10-25%", "25-50%", "50-100%"]
    if n >= 60:
        return [0.10, 0.30, 0.60, 1.0], ["top 10%", "10-30%", "30-60%", "60-100%"]
    if n >= 12:
        return [0.34, 0.67, 1.0], ["top 1/3", "mid 1/3", "bottom 1/3"]
    return [1.0], ["all"]


def plot_confidence_error_profile(rows: Sequence[dict[str, Any]], out_base: Path | str) -> list[str]:
    """Error-type composition across confidence-rank strata."""
    apply_style()
    n = len(rows)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6.0, 2.4))
        ax.text(0.5, 0.5, "no classified predictions", ha="center", va="center")
        ax.axis("off")
        return _save(fig, out_base)
    ordered = sorted(rows, key=lambda r: (-r["score"], r["prediction_id"]))
    edges, labels = _confidence_bin_edges(n)
    fig, ax = plt.subplots(figsize=(8.4, 3.7), layout="constrained")
    y_pos = np.arange(len(edges))[::-1]
    left = np.zeros(len(edges))
    bin_counts = []
    start = 0
    for bi, frac_edge in enumerate(edges):
        end = max(start + 1, int(round(frac_edge * n))) if frac_edge < 1.0 else n
        end = min(end, n)
        chunk = ordered[start:end]
        bin_counts.append(len(chunk))
        total = len(chunk) or 1
        for t in ERROR_TYPES:
            share = sum(1 for r in chunk if r["error_type"] == t) / total
            if share > 0:
                ax.barh(y_pos[bi], share, left=left[bi], color=ERROR_COLORS[t], height=0.62,
                        edgecolor="white", linewidth=0.5)
            left[bi] += share
        start = end
        if start >= n:
            start = n
    ax.set_yticks(y_pos, labels)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of classified predictions in bin")
    ax.set_title("Error composition by confidence rank (high-confidence predictions on top)")
    for bi, c in enumerate(bin_counts):
        ax.text(1.012, y_pos[bi], f"n={c}", va="center", fontsize=7.8, color=MUTED)
    handles = [Rectangle((0, 0), 1, 1, color=ERROR_COLORS[t], label=ERROR_LABELS[t]) for t in ERROR_TYPES]
    ax.legend(handles=_row_major(handles, 4), loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=7.6)
    return _save(fig, out_base)


def _row_major(handles: Sequence[Any], ncol: int) -> list[Any]:
    """Matplotlib fills legends column-major; reorder so rows read left-to-right."""
    rows = -(-len(handles) // ncol)
    return [handles[r * ncol + c] for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]


def _budget_ticks(ks: Sequence[str]) -> list[int]:
    ticks = list(range(0, len(ks), max(1, len(ks) // 14)))
    if len(ks) - 1 not in ticks:
        ticks.append(len(ks) - 1)
    if len(ks) > 12:
        ticks = [t for t in ticks if t == len(ks) - 1 or len(ks) - 1 - t >= 2]
    return ticks


# ---------------------------------------------------------------------------
# synthetic scene glyphs & drawing
# ---------------------------------------------------------------------------
def _rect(ax, bbox, **kw):
    x1, y1, x2, y2 = bbox
    return ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, **kw))


def _tint(color: str, alpha: float = 0.14) -> tuple:
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(color)
    return (r, g, b, alpha)


def _draw_person(ax, bbox, color=INK):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    def shape(points, fill):
        ax.fill([x1 + u*w for u, v in points], [y1 + v*h for u, v in points],
                color=fill, linewidth=0, zorder=2)

    shape([(0.25,.5),(.74,.5),(.7,.72),(.8,.94),(.65,.96),(.49,.63),
           (.37,.95),(.21,.95),(.27,.7)], "#254454")
    for left in (.21, .64):
        shape([(left,.94),(left+.15,.94),(left+.23,.97),(left+.23,.99),(left,.99)], color)
    skin = "#C7805C"
    shape([(.4,.14),(.57,.14),(.59,.25),(.38,.25)], skin)
    ax.add_patch(Ellipse((cx, y1+.11*h), .32*w, .16*h, fc=skin, zorder=2))
    shape([(.35,.14),(.31,.08),(.34,.04),(.43,.015),(.62,.02),(.69,.055),
           (.65,.084),(.47,.075),(.43,.13)], color)
    shape([(.38,.2),(.5,.23),(.6,.2),(.76,.23),(.84,.34),(.69,.37),
           (.73,.55),(.23,.55),(.27,.35),(.1,.33),(.2,.24)], "#4f847c")
    shape([(.11,.33),(.24,.35),(.22,.47),(.26,.55),(.19,.58),(.12,.48)], skin)
    shape([(.71,.37),(.83,.34),(.84,.41),(.98,.38),(.99,.43),(.78,.48)], skin)


def _draw_cup(ax, bbox, color=OBJECT):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    body = (x1 + w * 0.22, y1 + h * 0.22, x1 + w * 0.68, y1 + h * 0.78)
    ax.add_patch(FancyBboxPatch((body[0], body[1]), body[2] - body[0], body[3] - body[1],
                                boxstyle="round,pad=0.0,rounding_size=4", facecolor=_tint(color, 0.32),
                                edgecolor=color, lw=1.1))
    ax.add_patch(Ellipse((x1 + .45*w, body[1]), .46*w, .12*h, fc="#FFF1CD", ec=color))
    ax.add_patch(Arc((body[2], (body[1] + body[3]) / 2), w * 0.30, h * 0.42, theta1=-90, theta2=90, color=color, lw=1.2))


def _draw_chair(ax, bbox, color=OBJECT):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    ax.add_patch(Rectangle((x1 + w * 0.18, y1 + h * 0.12), w * 0.64, h * 0.36, facecolor=_tint(color, 0.30), edgecolor=color, lw=1.0))
    ax.add_patch(Rectangle((x1 + w * 0.10, y1 + h * 0.52), w * 0.80, h * 0.10, facecolor=_tint(color, 0.40), edgecolor=color, lw=1.0))
    for fx in (x1 + w * 0.16, x1 + w * 0.78):
        ax.plot([fx, fx], [y1 + h * 0.62, y2 - h * 0.04], color=color, lw=1.6)


def _draw_laptop(ax, bbox, color=OBJECT):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    ax.add_patch(Rectangle((x1 + w * 0.16, y1 + h * 0.14), w * 0.68, h * 0.48, facecolor=_tint(color, 0.32), edgecolor=color, lw=1.1))
    ax.add_patch(Rectangle((x1 + w * 0.06, y1 + h * 0.66), w * 0.88, h * 0.12, facecolor=_tint(color, 0.45), edgecolor=color, lw=1.1))


def _draw_dog(ax, bbox, color=INK):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    ax.add_patch(Ellipse(((x1 + x2) / 2, y1 + h * 0.55), w * 0.72, h * 0.42, facecolor=_tint(color, 0.30), edgecolor=color, lw=1.0))
    ax.add_patch(Circle((x1 + w * 0.20, y1 + h * 0.34), min(w, h) * 0.14, facecolor=_tint(color, 0.38), edgecolor=color, lw=1.0))
    for fx in (x1 + w * 0.30, x1 + w * 0.64):
        ax.plot([fx, fx], [y1 + h * 0.70, y2 - h * 0.04], color=color, lw=1.8)
    ax.plot([x1 + w * 0.84, x1 + w * 0.97], [y1 + h * 0.48, y1 + h * 0.30], color=color, lw=1.8)


_GLYPHS = {
    "person": _draw_person,
    "cup": _draw_cup,
    "chair": _draw_chair,
    "laptop": _draw_laptop,
    "dog": _draw_dog,
}


def _draw_glyph(ax, category: str, bbox):
    fn = _GLYPHS.get(category)
    if fn is not None:
        fn(ax, bbox)
    else:
        x1, y1, x2, y2 = bbox
        ax.add_patch(FancyBboxPatch((x1 + 0.25 * (x2 - x1), y1 + 0.25 * (y2 - y1)), 0.5 * (x2 - x1), 0.5 * (y2 - y1),
                                    boxstyle="round,pad=0.0,rounding_size=6", facecolor=_tint(OBJECT, 0.25),
                                    edgecolor=OBJECT, lw=0.9))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, category[:3], ha="center", va="center", fontsize=6.5, color=INK)


def _setup_scene_axes(ax, width: float, height: float, background_image: str | None = None):
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal")
    if background_image:
        from PIL import Image
        ax.imshow(Image.open(background_image).convert("RGB"))
    else:
        ax.add_patch(Rectangle((0, 0), width, height, facecolor=CANVAS, edgecolor="#ded8c8", lw=1.0, zorder=0))
        for gx in np.arange(80, width, 80):
            ax.plot([gx, gx], [0, height], color="#efeae0", lw=0.6, zorder=1)
        for gy in np.arange(80, height, 80):
            ax.plot([0, width], [gy, gy], color="#efeae0", lw=0.6, zorder=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#cfc8b7")
    ax.grid(False)


def _label(ax, xy, text, color, fontsize=9, ha="left", va="bottom", box_alpha=0.86):
    ax.text(xy[0], xy[1], text, fontsize=fontsize, color=color, ha=ha, va=va, zorder=8,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=color, lw=0.55, alpha=box_alpha))


def _draw_gt(ax, gt_entries: Iterable[dict[str, Any]], glyphs: bool, box_zorder: float = 5):
    for g in gt_entries:
        hb = g["human_bbox"]; ob = g["object_bbox"]
        if glyphs:
            _draw_glyph(ax, "person", hb)
            _draw_glyph(ax, g["object_category"], ob)
        _rect(ax, hb, fill=False, ec=GT, ls=(0, (4, 2.5)), lw=1.7, zorder=box_zorder)
        _rect(ax, ob, fill=False, ec=GT, ls=(0, (1.5, 1.8)), lw=1.7, zorder=box_zorder)
        ax.plot([(hb[0] + hb[2]) / 2, (ob[0] + ob[2]) / 2], [(hb[1] + hb[3]) / 2, (ob[1] + ob[3]) / 2],
                color=GT, ls=(0, (3, 2)), lw=1.0, zorder=box_zorder - 1)
        y = hb[1] - 6 if hb[1] > 26 else hb[3] + 15
        _label(ax, (hb[0], y), f"GT {g['object_category']} / {g['action']}", GT)


def _draw_preds(ax, pred_entries: Iterable[dict[str, Any]], glyphs: bool):
    entries = list(pred_entries)
    xmax = ax.get_xlim()[1]
    for rank, p in enumerate(entries):
        hb = p["human_bbox"]; ob = p["object_bbox"]
        if glyphs:
            _draw_glyph(ax, p["object_category"], ob)
        _rect(ax, hb, fill=False, ec=HUMAN, lw=1.9, zorder=6)
        _rect(ax, ob, fill=False, ec=OBJECT, lw=1.9, zorder=6)
        ax.plot([(hb[0] + hb[2]) / 2, (ob[0] + ob[2]) / 2], [(hb[1] + hb[3]) / 2, (ob[1] + ob[3]) / 2],
                color="#cb5737", lw=2, zorder=5)
        tag = f"#{rank + 1} " if len(entries) > 1 else ""
        text = f"{tag}{p['object_category']} / {p['action']}  {p['score']:.2f}"
        step = abs(ax.get_ylim()[0] - ax.get_ylim()[1]) * 0.065
        below = ob[3] + step * (rank + 1)
        y = below if below < max(ax.get_ylim()) else ob[1] - step * rank - step / 4
        # flip the label inside the panel when it would run past the right edge
        if ob[0] + 0.016 * xmax * len(text) > xmax:
            _label(ax, (ob[2], y), text, INK, ha="right")
        else:
            _label(ax, (ob[0], y), text, INK)


def render_prediction_case(case: dict[str, Any], out_base: Path | str, width: float, height: float,
                           background_image: str | None = None, glyphs: bool | None = None) -> list[str]:
    """Single-panel GT-vs-prediction drawing for one exported case."""
    apply_style()
    if glyphs is None:
        glyphs = background_image is None
    if case.get("owner") is not None:
        owner = case["owner"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
        for panel, entry, label, color in zip(
            axes, (vars(owner), case), ("First match", "Duplicate"), (GT, ERROR_COLORS["duplicate"])
        ):
            _setup_scene_axes(panel, width, height, background_image)
            _draw_preds(panel, [entry], glyphs)
            _draw_gt(panel, case.get("related_ground_truth", []), glyphs, box_zorder=7)
            panel.set_title(f"{label}  /  {entry['score']:.2f}", color=color, fontsize=13)
        prefix = "Synthetic  /  " if not background_image else ""
        fig.suptitle(f"{prefix}{case['image_id']}  ·  GT {case['matched_ground_truth_id']} already claimed")
        return _save(fig, out_base)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    _setup_scene_axes(ax, width, height, background_image)
    gts = case.get("related_ground_truth") or []
    if case.get("error_type") == "missed_GT":
        gts = [{"human_bbox": case["human_bbox"], "object_bbox": case["object_bbox"],
                "object_category": case["object_category"], "action": case["action"]}]
    has_pred = case.get("error_type") != "missed_GT" and "human_bbox" in case
    if has_pred:
        _draw_preds(ax, [dict(case)], glyphs)
    # GT boxes go on top so a coincident prediction cannot hide them
    _draw_gt(ax, gts, glyphs, box_zorder=7 if has_pred else 5)
    synthetic = background_image is None
    if case.get("error_type") == "missed_GT":
        title = f"missed_GT | {case['image_id']} | GT {case['object_category']} / {case['action']}"
    elif case.get("error_type") == "TP":
        title = f"TP | {case['image_id']} | score {case['score']:.2f}"
    else:
        title = f"{case['error_type']} | {case['image_id']} | score {case['score']:.2f}"
    if synthetic:
        title = "Synthetic | " + title
    if case["error_type"] == "interaction" and gts:
        title += f"\nPredicted {case['action']}  /  GT: " + ", ".join(sorted({g["action"] for g in gts}))
    elif case["error_type"] == "missed_GT":
        title += "\nNo true positive matched this interaction"
    elif case["error_type"] == "TP":
        title += "\nMatched boxes, category and action"
    ax.set_title(title, fontsize=11, color=ERROR_COLORS.get(case["error_type"], "#B33C35"))
    from matplotlib.patches import Patch
    handles = []
    if has_pred:
        handles += [Patch(facecolor="none", edgecolor=HUMAN, label="pred human"),
                    Patch(facecolor="none", edgecolor=OBJECT, label="pred object")]
    if gts:
        handles.append(Patch(facecolor="none", edgecolor=GT, label="GT (dashed)"))
    if handles:
        ax.legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.85, frameon=True,
                  facecolor=CANVAS, edgecolor="#ded8c8")
    return _save(fig, out_base)


def render_scene_comparison(gt_entries: Sequence[dict[str, Any]], pred_entries: Sequence[dict[str, Any]],
                            width: float, height: float, out_base: Path | str, title: str,
                            glyphs: bool = True, background_image: str | None = None) -> list[str]:
    """Two-panel GT vs predictions comparison on the same scene."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), layout="constrained")
    _setup_scene_axes(axes[0], width, height, background_image)
    _draw_gt(axes[0], gt_entries, glyphs)
    axes[0].set_title("Ground truth", fontsize=9.5)
    _setup_scene_axes(axes[1], width, height, background_image)
    preds = list(pred_entries)
    _draw_preds(axes[1], preds, glyphs)
    axes[1].set_title("Predictions (top-k by score, display only)", fontsize=9.5)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(facecolor="none", edgecolor=HUMAN, label="human box"),
                            Patch(facecolor="none", edgecolor=OBJECT, label="object box")],
                   loc="lower right", fontsize=7, frameon=True, facecolor=CANVAS, edgecolor="#ded8c8")
    fig.suptitle(title, fontsize=10.5, fontweight="bold")
    return _save(fig, out_base)


def plot_interaction_schematic(out_base: Path | str) -> list[str]:
    """Clean vector schematic explaining the human / object / interaction notation."""
    apply_style()
    W, H = 640, 400
    fig, ax = plt.subplots(figsize=(7.8, 4.9), layout="constrained")
    _setup_scene_axes(ax, W, H)
    p1 = [70, 50, 210, 350]
    c1 = [320, 230, 380, 300]
    p2 = [430, 70, 570, 360]
    ch = [505, 290, 615, 385]
    for bbox, cat in [(p1, "person"), (c1, "cup"), (p2, "person"), (ch, "chair")]:
        _draw_glyph(ax, cat, bbox)
    _rect(ax, p1, fill=False, ec=HUMAN, lw=2.0)
    _rect(ax, c1, fill=False, ec=OBJECT, lw=2.0)
    _rect(ax, p2, fill=False, ec=HUMAN, lw=2.0)
    _rect(ax, ch, fill=False, ec=OBJECT, lw=2.0)
    ax.plot([140, 350], [200, 265], color=INK, lw=1.4)
    ax.plot([500, 560], [215, 290], color=INK, lw=1.4)
    _label(ax, (214, 200), "#1 cup / hold  p=0.82", INK, fontsize=8.0)
    _label(ax, (214, 132), "#2 chair / sit_on  p=0.64", INK, fontsize=8.0)
    ax.set_title("HOI diagnostic notation: human box (blue) + object box (orange) + action (synthetic illustration)", fontsize=9.2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="none", edgecolor=HUMAN, lw=1.8, label="human box"),
                       Patch(facecolor="none", edgecolor=OBJECT, lw=1.8, label="object box"),
                       plt.Line2D([], [], color=INK, lw=1.3, label="interaction line")],
              loc="lower left", fontsize=7.4, frameon=True, facecolor=CANVAS, edgecolor="#ded8c8")
    return _save(fig, out_base)


# ---------------------------------------------------------------------------
# budget-sensitivity figures
# ---------------------------------------------------------------------------
def plot_budget_curves(metrics: Sequence[dict[str, Any]], out_base: Path | str,
                       title: str = "Precision / recall / F1 vs per-image prediction budget") -> list[str]:
    """P/R/F1 lines over per-image budgets (categorical x-axis; optional 95% bands)."""
    apply_style()
    ks = [str(m["budget"]) for m in metrics]
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(8.2, 4.3), layout="constrained")
    for key, color, marker, label in [("precision", "#08766b", "o", "micro precision"),
                                      ("recall", "#2d5f7c", "s", "micro recall"),
                                      ("f1", "#cb5737", "^", "micro F1")]:
        vals = [np.nan if m.get(key) is None else m.get(key) for m in metrics]
        ax.plot(x, vals, color=color, marker=marker if len(x) <= 14 else None, lw=1.8,
                ms=4.5, label=label)
        lo = [np.nan if m.get(f"{key}_ci_low") is None else m.get(f"{key}_ci_low") for m in metrics]
        hi = [np.nan if m.get(f"{key}_ci_high") is None else m.get(f"{key}_ci_high") for m in metrics]
        if np.isfinite(lo).any():
            ax.fill_between(x, lo, hi, color=color, alpha=0.13, lw=0)
    f1s = [(m.get("f1"), i) for i, m in enumerate(metrics) if m.get("f1") is not None]
    if f1s:
        vmax, imax = max(f1s)
        ax.annotate(f"F1 max {vmax:.3f} @ K={ks[imax]}", xy=(imax, vmax), xytext=(0.34, 0.90),
                    textcoords="axes fraction", ha="left", va="center", fontsize=8.4,
                    color="#a94326", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#a94326", lw=0.9,
                                    shrinkA=2, shrinkB=3))
    ax.set_xticks(_budget_ticks(ks), [ks[i] for i in _budget_ticks(ks)])
    ax.set_xlim(-0.7, len(ks) - 0.3)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("K = non-null HOI triplet predictions kept per image (ALL = no truncation)")
    ax.set_ylabel("value (micro over kept predictions)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    if any(m.get("precision_ci_low") is not None for m in metrics):
        ax.text(0.0, -0.24,
                "image-level paired bootstrap 95% bands; counting diagnostics on the supplied predictions - NOT detection mAP.",
                transform=ax.transAxes, fontsize=7.4, color=MUTED)
    return _save(fig, out_base)


def plot_budget_error_composition(breakdown: Sequence[dict[str, Any]], budgets: Sequence,
                                  out_base: Path | str, denominator: str = "kept") -> list[str]:
    """Stacked error-type composition per budget (share of kept predictions or of FP)."""
    apply_style()
    share_key = "share_of_kept" if denominator == "kept" else "share_of_fp"
    ks = [str(k) for k in budgets]
    x = np.arange(len(ks))
    types = [t for t in ERROR_TYPES if t != "TP"] if denominator == "fp" else list(ERROR_TYPES)
    fig, ax = plt.subplots(figsize=(9.4, 4.2), layout="constrained")
    bottom = np.zeros(len(ks))
    for t in types:
        vals = []
        for k in ks:
            row = next(r for r in breakdown if str(r["budget"]) == k and r["error_type"] == t)
            vals.append(row.get(share_key) or 0.0)
        vals = np.array(vals)
        ax.bar(x, vals, bottom=bottom, color=ERROR_COLORS[t], label=ERROR_LABELS[t],
               width=0.74 if len(ks) > 12 else 0.64, edgecolor="white", linewidth=0.4)
        bottom += vals
    if len(ks) <= 12:
        for xi, k in zip(x, ks):
            row = next(r for r in breakdown if str(r["budget"]) == k and r["error_type"] == "TP")
            denom = row["denominator_kept"] if denominator == "kept" else row["denominator_fp"]
            ax.text(xi, 1.015, f"n={denom:,}", ha="center", fontsize=6.8, color=MUTED)
    ticks = _budget_ticks(ks)
    ax.set_xticks(ticks, [ks[i] for i in ticks])
    ax.set_xlim(-0.7, len(ks) - 0.3)
    ax.set_ylim(0, 1.10 if len(ks) <= 12 else 1.03)
    ax.set_xlabel("K = non-null HOI triplet predictions kept per image")
    ax.set_ylabel("share of kept predictions" if denominator == "kept"
                  else "share of FP predictions (all non-TP outcomes)")
    ax.set_title("Error composition vs per-image prediction budget" if denominator == "kept"
                 else "False-positive composition vs per-image prediction budget")
    handles, _labels = ax.get_legend_handles_labels()
    ax.legend(handles=_row_major(handles, 4), loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=7.6)
    return _save(fig, out_base)
