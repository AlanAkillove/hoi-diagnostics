# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project uses [Semantic Versioning](https://semver.org/).

## 0.1.1 - 2026-12-28

- Fixed image bootstrap denominators for recall, image fraction with TP and paired recall
  differences against ALL (mean and percentile bounds). Recompute these fields from v0.1.0 runs.
  Undefined draws are excluded and entirely undefined comparisons return null.
- Recomputed all 33 UPT-R50 budgets on the frozen 512-source cache with seed 20261228.
  K=3 recall CI changed from [0.415, 0.481] to [0.405, 0.494]. Point precision, recall and F1,
  precision and F1 intervals, TP retention and output fractions are unchanged.
- Corrected the F1 improvement threshold and HICO references. Added an online synthetic
  report, UPT conversion example and aggregate budget CSV.

## 0.1.0 - 2026-12-28

First public release candidate.

### Added

- **Core package `hoi_diag`** — typed schema/loaders (`taxonomy.json`, `ground_truth.json`,
  `predictions.json`/JSONL/.gz), continuous half-open IoU matching, the `diag_hoi` 7-way error
  taxonomy (+ GT-side missed GT), geometric coverage, conditional action ranking, conditional
  action multi-label metrics (AP / F1 / BCE / Brier / ECE with explicit masks), support-aware
  per-image / per-object / per-action summaries and typical-case export.
- **CLI `hoi-diag`** with `demo`, `diagnose`, `budget` and `report` subcommands.
- **Prediction budget sweep** (`budget_sensitivity`): per-image Top-K of non-null predictions,
  classification re-run per budget, TP retention, compression ratio, error composition,
  optional image-level paired bootstrap and paired deltas vs `ALL`.
- **Synthetic demo** (10 abstract scenes, no external data) with a self-contained HTML report
  (inline CSS, base64 PNG figures, no JavaScript/CDN) and consistent figures.
- **Figures** in `assets/`: architecture diagram, notation schematic, synthetic GT-vs-prediction
  panels, error-type case drawings, and statistical figures; sample report `assets/sample_report.html`.
- **Case studies** in `docs/case_studies/`: prediction budget sensitivity and TF32 numerical stability
  (aggregate statistics from real UPT-R50 runs on consumed HICO-DET train sources).
- **Documentation**: README (English / Chinese), `docs/{data_format,protocols,quickstart,history_and_validation}.md`,
  `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, GitHub Actions CI (Python 3.10 and 3.12).
- **Tests**: 77 tests — synthetic unit tests (schema/IoU/taxonomy/coverage/ranking/metrics/budget),
  pipeline/CLI integration, self-contained HTML, and a guarded real-data parity regression
  (`HOI_DIAG_PARITY_REPO`, 512-source cache reproduces the archived counts exactly).

### Fixed

- Pair-record validation is symmetric: triplet rows and at most one pair record may share a box-pair key
  (first score per action kept in the pair-level lookup table).
- TF32 experiment accounting: the number of predictions that change error type is **21 / 18,632 (0.11%)**;
  an earlier draft's "42" was the sum of absolute per-type count differences (each transition double-counted).
- Budget conclusions refined: the coarse grid (K = 1/5/10/…) suggested the F1 peak at K = 5; the extended
  sweep (K = 1..30, 50, 100, ALL) locates it at **K = 3 (F1 0.424)**.
- Clean-up of unused helpers and parameters; protocol name constants shared between modules.
