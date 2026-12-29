# HOI-Diagnostics

**找出人–物交互检测器在哪一步出错。**

工具仅需 CPU、NumPy 和 Matplotlib。输入预测结果与真值，`hoi-diag` 区分定位、配对和动作错误，并分析每张图保留多少条预测会怎样影响结果。

[![CI](https://github.com/AlanAkillove/hoi-diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/AlanAkillove/hoi-diagnostics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10–3.12-08766b)
[![License](https://img.shields.io/github/license/AlanAkillove/hoi-diagnostics)](LICENSE)
[![Release](https://img.shields.io/github/v/release/AlanAkillove/hoi-diagnostics)](https://github.com/AlanAkillove/hoi-diagnostics/releases/latest)

[快速开始](#快速开始) · [示例报告](https://alanakillove.github.io/hoi-diagnostics/) · [案例研究](#案例研究) · [文档](#文档) · [English](README.md)

![Two people, two cups, correct boxes and swapped pairings](assets/figures/overview.png)

## 预测预算能揭示什么？

在 512 张 HICO-DET 训练来源图像上，每图保留得分最高的 **3 条**非空预测，仅留下 **0.59% 的预测**，却保留了 **55.8% 的真阳性**。micro F1 在这一档达到峰值 **0.4238**（95% CI 0.395–0.454）。

![Precision, recall and F1 by budget](assets/case_studies/prediction_budget/precision_recall_curve.png)

UPT-R50 已接触过这些训练来源。最佳预算会随检测器和数据集变化。截断只减少输出量，不会加速推理。

## 快速开始

```bash
git clone https://github.com/AlanAkillove/hoi-diagnostics.git
cd hoi-diagnostics
python -m pip install -e .
hoi-diag demo --output demo_output
```

浏览器打开 `demo_output/report.html`。示例在本地生成 10 个合成场景。替换以下命令中的三个 [JSON 文件](examples/synthetic/) 即可分析自己的预测。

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

[UPT 输出转换示例](examples/integrations/upt/)

## 诊断能力

每条非空预测属于 **7 类预测结果（1 类正确预测与 6 类错误）** 之一。首次正确匹配真值的预测为 TP。其余分为人框、物框、双框、配对、动作和重复预测错误。漏检单独按真值统计。

**框和动作都正确，为什么仍算误报？** 在图 07 中，得分 0.90 的预测已命中该真值，得分 0.80 的预测重复命中同一条记录。

![First match and duplicate](assets/figures/cases/case_duplicate.png)

覆盖率检查人、物和配对是否被预测触达。条件排名只在类别正确的配对上评估真值动作名次。多标签评估提供带掩码的 AP、F1 和校准诊断。

## 示例报告

[在线查看合成示例报告](https://alanakillove.github.io/hoi-diagnostics/)

[下载离线 HTML](https://raw.githubusercontent.com/AlanAkillove/hoi-diagnostics/main/assets/sample_report.html) 后在本地打开。示例的 19 条分类预测中有 5 条 TP、14 条 FP，其中 4 条为错配。12 条真值中漏检 7 条。CSV 与 JSON 保存逐条判定依据。

![Report overview](assets/figures/report_preview.png)

## 案例研究

- [预测预算](docs/case_studies/prediction_budget.md) · 在 33 档预算中，K=14 首次保留至少 90% 的 TP。
- [TF32 稳定性](docs/case_studies/tf32_stability.md) · 18,632 条对齐预测中有 21 条改变归因，命中真值集合保持一致。

## 架构

![Inputs, validation and matching, diagnostic analysis, reports](assets/figures/architecture.png)

## 文档

[CLI 与 Python API](docs/quickstart.md) · [数据格式](docs/data_format.md) · [协议和分母](docs/protocols.md) · [验证记录](docs/history_and_validation.md)

## 验证与限制

运行 `python -m unittest discover -s tests`。可选一致性测试需要外部归档。本工具诊断离散预测，不计算官方检测 mAP。分数用于排序，未必经过概率校准。

## 参考文献

- HICO · Y.-W. Chao et al., [HICO: A Benchmark for Recognizing Human-Object Interactions in Images](https://openaccess.thecvf.com/content_iccv_2015/papers/Chao_HICO_A_Benchmark_ICCV_2015_paper.pdf), ICCV 2015.
- HICO-DET · Y.-W. Chao et al., [Learning to Detect Human-Object Interactions](https://arxiv.org/abs/1702.05448), WACV 2018.
- UPT（Unary-Pairwise Transformer）：F. Z. Zhang 等，CVPR 2022 — https://arxiv.org/abs/2112.01838
- Diag-HOI 错误类型学：neu-vi/Diag-HOI — https://github.com/neu-vi/Diag-HOI
- DETR：N. Carion 等，ECCV 2020 — https://arxiv.org/abs/2005.12872

本包中的 `diag_hoi` 分类器是依据公开定义独立重写的实现，不包含 Diag-HOI 源码。

## 许可

代码：MIT（见 [LICENSE](LICENSE)）。不重分发任何数据集、模型权重或第三方源码；
参见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
