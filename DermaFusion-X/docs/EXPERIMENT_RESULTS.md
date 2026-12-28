# Measured results

[Per-run budgets, timing and held-out scores](RUNS.md) · [Subgroups](FAIRNESS_REPORT.md) · [Limitations](RESEARCH_LIMITATIONS.md)

The [PAD study](ABLATION_STUDY.md) uses all eligible photographs. The quality-aware model had the best mean validation macro F1. Seed 43 was selected within that family by validation macro F1 (.7326). Its held-out accuracy was 77.06% with a 95% patient bootstrap interval of 72.16–81.95% (2,000 resamples, 206 patients). Its balanced accuracy was .6947, macro F1 .7197, macro specificity .9473, macro AUROC .9375 and macro average precision .7483. The interval excludes training variability.

## Larger experiments

| Task | Test images | Accuracy | Macro F1 |
|---|---:|---:|---:|
| ISIC eight supported labels, image | 89 | .6292 | .5525 |
| ISIC, image and available clinical fields | 89 | .6067 | .5457 |
| PAD to ISIC, four diagnoses mapped to binary | 53 | .7170 | .6801 |
| PAD and ISIC pooled, same mapping | 258 | .9225 | .8860 |
| Binary collection, image | 999 | .9119 | .9118 |

The binary head predicted 441 of 500 malignant and 470 of 499 benign folder labels correctly. Sensitivity was 88.2% and specificity 94.19%. The 59 missed malignant labels and lack of patient identifiers limit interpretation. These scores describe the supplied folder labels only.

The PAD-only binary head classified 28 of 37 positive and 10 of 16 negative ISIC cases correctly. The pooled task includes both domains during training. Neither experiment establishes generalization to the unrelated local binary folder collection.

## Balanced pilots

| Task | Test images | Accuracy | Macro F1 |
|---|---:|---:|---:|
| PAD EfficientNetB0 | 45 | .4222 | .3820 |
| PAD ResNet50 | 45 | .4889 | .4735 |
| PAD ViT-Tiny | 45 | .5111 | .4911 |
| ISIC image | 49 | .4490 | .3798 |
| ISIC with clinical fields where available | 49 | .5510 | .4825 |
| Binary folders | 16 | .9375 | .9373 |
| Pooled four-diagnosis mapping | 16 | .8750 | .8730 |
| PAD to ISIC | 16 | .8125 | .8118 |

ResNet50 led the small architecture comparison by validation macro F1 (.5028). The best test score alone is not a selection criterion. Pilot rows are subsets of the larger experiments. Their different case mixes prevent direct comparison. The larger ISIC run did not reproduce the apparent pilot benefit of fusion.

The seed 43 research flag identified both unrelated photographs from scikit-learn's sample images. It flagged 11.47% of PAD test inputs. Two unrelated cases are insufficient to estimate unfamiliar-input sensitivity. For one exploratory check of explanation stability on a seed 42 test example, mean absolute Grad-CAM differences were .0085 after horizontal reversal and .4001 with a randomized classifier. Grad-CAM++ differences were .0074 and .0081, a weak randomization response worth investigating.

## Reliability extension

See the [patient-wise study](RELIABILITY.md) for six-fold evaluation, split conformal sets, paired statistics and explanation sanity checks. The additional conformal fit is separate from dashboard inference. Grad-CAM++ showed weak sensitivity to classifier randomization.
