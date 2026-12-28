# Third-party notices

This repository contains only original source code, documentation, synthetic demonstration data
(generated geometry, no photographs) and aggregate result figures. **No third-party source code,
dataset, image, annotation, model weight or prediction cache is bundled or redistributed.**

## Runtime dependencies (installed by pip, not bundled)

| Package | License | Use |
|---|---|---|
| NumPy | BSD-3-Clause | array / IoU / matching computations |
| Matplotlib | Matplotlib License (PSF-based, BSD-compatible) | figures |

Optional, test-only: **scikit-learn** (BSD-3-Clause) is used by one test as a numerical cross-check of the
`average_precision` implementation when it is installed; the package does not import it.

## Referenced works (terminology and protocol definitions only)

- HICO · Y.-W. Chao et al., [HICO: A Benchmark for Recognizing Human-Object Interactions in Images](https://openaccess.thecvf.com/content_iccv_2015/papers/Chao_HICO_A_Benchmark_ICCV_2015_paper.pdf), ICCV 2015.
- HICO-DET · Y.-W. Chao et al., [Learning to Detect Human-Object Interactions](https://arxiv.org/abs/1702.05448), WACV 2018.
  HICO-DET images and annotations are **not** included.
- **UPT (Unary-Pairwise Transformer)** — F. Z. Zhang, D. Campbell, S. Gould, CVPR 2022 (arXiv:2112.01838).
  The UPT source code and the official R50 weights are **not** included in this repository.
- **Diag-HOI error taxonomy** — neu-vi/Diag-HOI (https://github.com/neu-vi/Diag-HOI). The repository ships
  no license file; accordingly **no Diag-HOI source code is copied** here. The `diag_hoi` classifier is an
  independent clean-room implementation written from the publicly documented taxonomy definitions.
- **DETR** — N. Carion et al., ECCV 2020 (arXiv:2005.12872) — background reference for the detector
  backbone used by UPT; not included.

## Data shown in figures and case studies

All figures in `assets/figures/` and `assets/sample_report.html` are generated from the synthetic demo
dataset (geometric drawings, no photographs). The case studies in `docs/case_studies/` report **aggregate
statistics** (counts, curves, heatmaps, histograms) computed from a local run on consumed HICO-DET training
sources; no raw images, annotations, predictions or weights are reproduced.

## License of this repository

The MIT license in `LICENSE` applies to the source code of this repository only. It does not grant rights
to any dataset, image, model weight or third-party work referenced above.
