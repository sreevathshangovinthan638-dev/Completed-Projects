# Reliability study · PAD-UFES-20

The three experiments below use different fitting rules. Keep their results separate. The test cohort was analyzed in earlier experiments, so all follow-up comparisons are exploratory. None of these analyses evaluates screening benefit.

## Prediction sets

We used 1,148 original training images to fit a new quality-aware head for eight fixed epochs. GroupShuffleSplit with seed 42 reserved 181 patients from the training partition for calibration. The new model used no calibration rows to fit the encoder, clinical transformations or head. The frozen encoder uses ImageNet weights. This experiment uses unscaled softmax scores and a separate head from the existing dashboard.

For each calibration patient, take the largest value of 1 minus the true-class probability across their photographs. At a target error rate of 10%, take the 164th smallest of the 181 patient scores. Include every label whose score is at most 0.980907. Equal scores are included. An empty prediction set requires abstention.

| Test statistic | Result |
|---|---:|
| Patients with the correct label included on every photograph | 200 / 206 (97.09%) |
| Images with the correct label included | 334 / 340 (98.24%) |
| Mean labels per prediction set | 2.13 of 6 |
| Single-label sets | 123 / 340 |
| Empty sets | 0 |

Set coverage is different from top-class accuracy. A larger set can achieve high coverage while leaving substantial ambiguity. The finite-sample interpretation assumes exchangeable patient groups. Prior exploration of this cohort, distribution shifts and patient selection limit that interpretation. The threshold is specific to this fit and should never be applied to the previous validation-selected checkpoints.

## Paired statistical validation

We compared the original full-budget seed 42 quality gate and image-only head on the same 340 PAD test images. The observed accuracy difference was **+10.88 percentage points** (75.29% versus 64.41%). A 95% percentile interval from 10,000 patient-cluster bootstrap samples was **+5.98 to +15.76 points**. The unit of resampling was a patient and the estimand was image-weighted accuracy. All photos for a sampled patient traveled together.

A two-sided Monte Carlo test swapped model assignments for entire patients under the exchangeability null. No simulated absolute difference among 10,000 swaps reached the observed difference. The plus-one p-value was approximately 0.00010. This is one post hoc contrast with no multiplicity correction. It does not isolate the contribution of image quality, include training-seed uncertainty or test superiority over a published study. See the [seven-head ablation](ABLATION_STUDY.md).

## Six patient-grouped development folds

We used 1,788 train and validation images from 1,103 patients. All 340 original test images remained outside every fold. StratifiedGroupKFold used shuffle and seed 42. Preprocessing and head training restarted inside each fold, with no validation-based early stopping. Every evaluation fold contained all six diagnoses. Figures are unweighted means and sample standard deviations over folds.

| Metric | Mean | SD |
|---|---:|---:|
| Accuracy | .7534 | .0151 |
| Balanced accuracy | .6347 | .0647 |
| Macro F1 | .6423 | .0494 |
| Macro one-vs-rest AUROC | .9256 | .0043 |

These folds share training patients across fits. Their standard deviation is descriptive and does not form a confidence interval.

## Comparison with the base paper

[Wang et al., DermaCalibra, Table 1](https://www.mdpi.com/2075-4418/16/4/630) reports the same six PAD diagnostic categories. The table below uses the same metric names and percentages for context.

| Study | Test images | Accuracy | Balanced accuracy | Macro AUROC |
|---|---:|---:|---:|---:|
| DermaCalibra, published | 383 | 85.60 | 84.20 | 96.90 |
| DermaFusion-X, validation-selected quality seed 43 | 340 | 77.06 | 69.47 | 93.75 |

Our exclusions and test identities differ. The paper describes 1,532 training and 383 validation photos. Our retained split has 1,441 and 347 respectively. The six development folds above do not reproduce the paper's test cohort. No paired comparison against DermaCalibra is supportable without aligned cases and predictions. The within-project paired test is the controlled comparison.

## Heatmap stability and sanity check

We sampled one image per patient for 32 PAD test patients using seed 42. We held the original predicted class fixed. We compared the highest positive intensity regions above or at the 90th percentile using intersection over union (IoU), reversing the horizontal flip before comparison. The randomization control reset the last classifier layer once. No flat maps were excluded in this sample.

| Method | Median flip IoU | Median randomized-head IoU |
|---|---:|---:|
| Grad-CAM | .668 | .085 |
| Grad-CAM++ | .858 | .881 |

Grad-CAM++ remained similar after randomization. This weak response limits its use as a class-specific explanation. Stable heatmaps are not lesion masks. No verified segmentation masks were found in the local collections. No lesion boundary accuracy is claimed.

## Reproduce locally

Follow [setup](USER_GUIDE.md) and run the full PAD image and quality heads for seed 42 using the saved split. Use the notebook sections 37a–37c or run the following from the project directory.

```sh
python DermaFusionX_Master.py --mode reliability
```

The fixed protocol is in src/research.py. The command verifies the manifest version and label order and writes aggregate values to results/comparisons/reliability.json. It records elapsed time and process memory at completion, which is not peak memory. The first run took 32.78 seconds with cached features and ended at 587.7 MB resident memory. For the original runs see [timing and calibration](RUNS.md).
