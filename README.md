# HOI-Diagnostics

**Understand where and why human–object interaction detectors fail.**

This CPU-only toolkit uses NumPy and Matplotlib. Given scored predictions and ground truth, `hoi-diag` separates localization, pairing and action errors and shows what changes when you keep fewer predictions.

[![CI](https://github.com/AlanAkillove/hoi-diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/AlanAkillove/hoi-diagnostics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10–3.12-08766b)
[![License](https://img.shields.io/github/license/AlanAkillove/hoi-diagnostics)](LICENSE)
[![Release](https://img.shields.io/github/v/release/AlanAkillove/hoi-diagnostics)](https://github.com/AlanAkillove/hoi-diagnostics/releases/latest)

[Quick start](#quick-start) · [Demo report](https://alanakillove.github.io/hoi-diagnostics/) · [Case studies](#case-studies) · [Documentation](#documentation) · [中文说明](README.zh-CN.md)

![Two people, two cups, correct boxes and swapped pairings](assets/figures/overview.png)

## What can it reveal?

On 512 HICO-DET training images, keeping the **top 3** non-null predictions per image retained **55.8% of true positives** with only **0.59% of predictions**. Micro F1 peaked at **0.4238** (95% CI 0.395–0.454).

![Precision, recall and F1 by budget](assets/case_studies/prediction_budget/precision_recall_curve.png)

These UPT-R50 results describe training sources the model has seen. The best budget can change with the detector and dataset. Truncation reduces output size without accelerating inference.

## Quick start

```bash
git clone https://github.com/AlanAkillove/hoi-diagnostics.git
cd hoi-diagnostics
python -m pip install -e .
hoi-diag demo --output demo_output
```

Open `demo_output/report.html` in a browser. The demo creates ten synthetic scenes locally. To use your own data, replace the three [example JSON files](examples/synthetic/) in this command.

```bash
hoi-diag diagnose --gt examples/synthetic/ground_truth.json --pred examples/synthetic/predictions.json --taxonomy examples/synthetic/taxonomy.json --output my_report
```

### Python API

```python
from hoi_diag import load_ground_truth, load_predictions, load_taxonomy, run_diagnosis

tax = load_taxonomy("examples/synthetic/taxonomy.json")
gt = load_ground_truth("examples/synthetic/ground_truth.json", tax)
pred = load_predictions("examples/synthetic/predictions.json", tax)
print(run_diagnosis(gt, pred, tax)["summary"]["detection_metrics"]["tp"])  # 5
```

[Convert UPT outputs](examples/integrations/upt/)

## Diagnostic capabilities

Each non-null prediction receives one of **seven outcomes**. A true positive matches a free GT interaction. The six error types distinguish missed human or object boxes, failure of both boxes, wrong pairing, wrong action and duplicate claims. Missed GT is counted separately.

**Why is a correct-looking prediction a false positive?** In image 07 the 0.90 prediction already claimed the annotated interaction. The 0.80 prediction repeats that claim.

![First match and duplicate](assets/figures/cases/case_duplicate.png)

Coverage measures whether the person, object and pair were reached. Conditional ranking tests the correct action only on category-correct pairs. Multi-label evaluation adds masked AP, F1 and calibration diagnostics.

## Sample report

[Open the live synthetic report](https://alanakillove.github.io/hoi-diagnostics/)

[Download the offline HTML](https://raw.githubusercontent.com/AlanAkillove/hoi-diagnostics/main/assets/sample_report.html) and open it locally. The demo has 19 classified predictions, 5 TP and 14 FP. Four false positives come from swapped pairs. Seven of 12 GT interactions were missed. CSV and JSON files preserve the individual decisions.

![Report overview](assets/figures/report_preview.png)

## Case studies

- [Prediction budget](docs/case_studies/prediction_budget.md) · K=14 first reaches 90% TP retention across 33 budgets.
- [TF32 stability](docs/case_studies/tf32_stability.md) · 21 of 18,632 aligned predictions changed outcome. The set of matched GT records stayed identical.

## Architecture

![Inputs, validation and matching, diagnostic analysis, reports](assets/figures/architecture.png)

## Documentation

[CLI and Python API](docs/quickstart.md) · [Data format](docs/data_format.md) · [Protocols and denominators](docs/protocols.md) · [Validation history](docs/history_and_validation.md)

## Validation and limitations

Run `python -m unittest discover -s tests`. Optional parity checks require an external archive. The toolkit diagnoses hard predictions and does not compute official detection mAP. Scores determine order and may be uncalibrated.

## References

- HICO · Y.-W. Chao et al., [HICO: A Benchmark for Recognizing Human-Object Interactions in Images](https://openaccess.thecvf.com/content_iccv_2015/papers/Chao_HICO_A_Benchmark_ICCV_2015_paper.pdf), ICCV 2015.
- HICO-DET · Y.-W. Chao et al., [Learning to Detect Human-Object Interactions](https://arxiv.org/abs/1702.05448), WACV 2018.
- UPT (Unary-Pairwise Transformer): F. Z. Zhang et al., CVPR 2022 — https://arxiv.org/abs/2112.01838
- Diag-HOI error taxonomy: neu-vi/Diag-HOI — https://github.com/neu-vi/Diag-HOI
- DETR: N. Carion et al., ECCV 2020 — https://arxiv.org/abs/2005.12872

The `diag_hoi` classifier in this package is an independent clean-room implementation written from the
publicly documented taxonomy; no Diag-HOI source code is included.

## License

Code: MIT — see [LICENSE](LICENSE). No dataset, model weight or third-party source code is redistributed;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
