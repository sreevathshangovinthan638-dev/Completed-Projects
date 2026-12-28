# Final results and evidence

Explainable Multimodal Deep Learning System for Early Skin Cancer Detection and Malignancy Risk Prediction. This assessment uses existing local checkpoints and audited data. No models were retrained during the evaluation.

### Which result should be used?

For the primary six-class PAD task, use the quality-aware EfficientNetB0 and clinical MLP gate, seed 43. It classified 262 of 340 images correctly. The missing-aware gate tied its test accuracy and macro F1. The quality feature has no demonstrated incremental gain on these two metrics.

| Checkpoint / task | Test n | Accuracy | Macro F1 | Bal. acc. | AUROC | Avg. prec. |
| --- | --- | --- | --- | --- | --- | --- |
| PAD / selected gate | 340 | 77.06% | 0.7197 | 0.6947 | 0.9375 | 0.7483 |
| ISIC / image only | 89 | 62.92% | 0.5525 | 0.5563 | 0.8503 | 0.5980 |
| ISIC / selected gate | 89 | 60.67% | 0.5457 | 0.5578 | 0.8336 | 0.5895 |
| Binary folders / image | 999 | 91.19% | 0.9118 | 0.9119 | 0.9690 | 0.9692 |
| PAD to ISIC / binary | 53 | 71.70% | 0.6801 | 0.6909 | 0.8159 | 0.7900 |
| Pooled / binary | 258 | 92.25% | 0.8860 | 0.8766 | 0.9761 | 0.9569 |

The highest full-run accuracy, 92.25%, comes from pooling two sources into a narrower two-label task. It cannot rank models against the six-class PAD or eight-class ISIC tasks. ISIC image-only leads on held-out macro F1, while the gate led on validation.

### What the audit verified

All 34 benchmark checkpoints reproduced the stored confusion counts and metrics. Two legacy classifiers matched their original accuracies. One smoke head and two four-image tuning checks were also scored. The 46 result rows refer to 39 distinct checkpoint paths, including 3 diagnostics. Repeated tests of one checkpoint are not new training runs.

The selected PAD head detected 9 of 40 SCC and 3 of 5 melanoma images. The results cannot establish early detection, clinical safety or care recommendations.

## Datasets and evaluation design

| Source | Raw | Excluded | Train | Validation | Test | Eligible |
| --- | --- | --- | --- | --- | --- | --- |
| PAD-UFES-20 | 2,298 | 170 | 1,441 | 347 | 340 | 2,128 |
| ISIC folders | 2,357 | 540 | 1,453 | 275 | 89 | 1,817 |
| Binary folders | 10,605 | 145 | 8,033 | 1,428 | 999 | 10,460 |
| Total | 15,260 | 855 | 10,927 | 2,050 | 1,428 | 14,405 |

Every image was decoded and checked against its stored dimensions and SHA-256. The inventory contains 194 extra byte copies. Exclusion reasons overlap. No known patient, lesion, image ID, exact hash or recorded perceptual hash crossed eligible partitions.

Of 2,298 PAD rows matched to the source, 2,128 remained eligible. Of 1,860 ISIC training-table matches, 1,450 eligible images had at least one usable clinical feature. The 2020 tables matched no local filenames. The binary folders lack reliable patient identifiers. Unknown patient overlap remains possible.

### Selection and scope

We selected the family with the highest mean validation macro F1 and then its strongest validation seed. Full PAD runs use 1,441 training images and 347 validation images. Smaller image encoders trained on 180 examples. An enlarged held-out evaluation changes only their test set.

Precision, sensitivity, specificity, F1, AUROC and average precision are macro averages across supported classes unless stated. Average precision summarizes the precision-recall curve. ECE uses ten confidence bins. Brier is the sum of squared class errors per image, averaged over images.



Pooled and external runs restrict both sources to BCC, SCC and MEL versus NEV. External uses PAD training and ISIC testing. Pooled includes both sources in training. These tasks do not include the separate binary collection.

## PAD and the existing system

| Checkpoint / task | Test n | Accuracy | Macro F1 | Bal. acc. | AUROC | Avg. prec. |
| --- | --- | --- | --- | --- | --- | --- |
| Legacy ViT / retained | 340 | 28.24% | 0.0932 | 0.1494 | 0.5814 | 0.2001 |
| Legacy MLP / retained | 340 | 73.24% | 0.6299 | 0.6709 | 0.9210 | 0.6473 |
| EfficientNetB0 / seed 43 | 340 | 60.88% | 0.5712 | 0.5618 | 0.8774 | 0.6280 |
| Missing gate / seed 43 | 340 | 77.06% | 0.7197 | 0.6947 | 0.9375 | 0.7484 |
| Quality gate / seed 43 | 340 | 77.06% | 0.7197 | 0.6947 | 0.9375 | 0.7483 |

The original ViT and clinical MLP reproduced 28.32% and 73.12% accuracy on 346 test images. Matching the retained 340 by image ID gives the figures above. Training protocols differ. Compared with the matched legacy MLP, the selected gate gained 3.82 percentage points. The paired 95% interval is -0.93 to +8.63 points, with unadjusted p = .156.

### Published comparison on six PAD diagnoses

| Source | Test n | Accuracy | Bal. acc. | Macro F1 | AUROC |
| --- | --- | --- | --- | --- | --- |
| DermaCalibra / published | 383 | 85.60% | 84.20% | .8223* | .9690 |
| DermaFusion-X / local | 340 | 77.06% | 69.47% | .7197 | .9375 |

Wang et al. report 1,532 training, 383 validation and 383 test images. The paper and this project share diagnostic categories and metric definitions but differ in exclusions and test membership. The observed accuracy gap is -8.54 points. No statistical test against the paper is justified. *Macro F1 is the mean of six rounded class F1 scores in Table 2.

Reference: Wang et al., DermaCalibra, Diagnostics 16(4), 630, Tables 1 and 2. https://doi.org/10.3390/diagnostics16040630

### Matched patient statistics

Across 206 held-out patients, the selected checkpoint had a 95% patient bootstrap accuracy interval of 72.16% to 81.95% (2,000 resamples). The seed 42 quality-versus-image comparison gained 10.88 points, with a 95% interval of 5.98 to 15.76 points. The exploratory patient sign-flip p-value was approximately .00010 using 10,000 draws.

The seed 43 comparisons in EXISTING_VS_PROPOSED.csv use the same patient-block resampling unit. Comparisons are post hoc, without multiplicity correction. Reusing this test cohort cannot establish independent replication.

## PAD quality-aware fusion

Selected run: pad_efficientnet_quality_full_43. The matrix uses rows for recorded labels and columns for predictions. The learning curves show the original fit, including epochs after the best validation checkpoint.

| Precision | Sensitivity | Specificity | ECE | Brier | NLL | MC coverage | Kept acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.7980 | 0.6947 | 0.9473 | 0.0661 | 0.3529 | 0.6328 | 91.47% | 77.81% |



SCC recall was 22.5%. Of 40 SCC images, 27 were classified as BCC. The melanoma sensitivity estimate rests on only five images. The selected head has 148,998 trainable parameters and a frozen image encoder.

Accuracy was 75.0% among 108 images recorded as female and 69.7% among 99 recorded as male. Sex was unavailable for 133. Accuracy was 71.1% on 128 type-2 images and 75.0% on 48 type-3 images. Group sizes and diagnosis mix limit interpretation.

On the seed 42 paired 32-image check, accuracy fell from 71.88% clean to 50.00% with noise, 62.50% with blur and 68.75% with brightness or contrast changes. Contrast correction of flagged images changed 12 seed 43 predictions for one additional correct result.

## ISIC image classification

Run: isic_efficientnet_image_full_42. The image-only head scored 56/89. The clinical gate selected by validation scored 54/89. Its macro F1 was .5457 versus .5525 for image only. Test ranks are descriptive.

| Precision | Sensitivity | Specificity | ECE | Brier | NLL | MC coverage | Kept acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5716 | 0.5563 | 0.9447 | 0.0442 | 0.5157 | 1.1227 | 94.38% | 63.10% |



Of the original nine folders, no eligible seborrheic keratosis examples remained after exclusions. The original nine-output pilot had only two training images for that category and no held-out support. Its 12.5% validation accuracy is excluded from test comparisons.

The ISIC quality gate reached 60.67% accuracy with available fields and 55.06% when every clinical field was masked. This within-checkpoint difference does not show that the gate beats a separately trained image model.

The reference check flagged 102 label disagreements before final filtering, including previously excluded examples. No known reference conflicts remain in the scored cohort.

## Binary collection and transfer

Run: mel_efficientnet_image_full_42. The head correctly predicted 441 of 500 malignant and 470 of 499 benign folder labels. Malignant sensitivity was 88.20% and specificity 94.19%.

| Precision | Sensitivity | Specificity | ECE | Brier | NLL | MC coverage | Kept acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.9134 | 0.9119 | 0.9119 | 0.0306 | 0.1339 | 0.2250 | 89.79% | 94.54% |



The binary labels indicate folder membership. They do not verify histological melanoma or patient independence. No patient records were inferred or filled in for this collection.

| PAD-trained binary head | Correct | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| PAD source holdout | 190 / 205 | 92.68% | .8846 |
| ISIC target holdout | 38 / 53 | 71.70% | .6801 |
| ISIC with train-mean alignment | 40 / 53 | 75.47% | .6140 |

The exploratory shift subtracts the ISIC training mean and adds the PAD training mean in feature space. No held-out features or labels were used to estimate the shift. Two more correct predictions coincided with lower macro F1. The original checkpoint remains the reference.

## Ablation and uncertainty



Three-seed PAD accuracy was highest for concatenation at 75.98%. Both missing-aware and quality gates averaged 75.69% with macro F1 .6935. Removing all clinical fields reduced quality-gate accuracy to 60.20% on average. The standalone image model averaged 61.76%.

### Calibration and selective prediction

| Model | Raw ECE | Scaled ECE | Brier | NLL | Retained | Kept acc. |
| --- | --- | --- | --- | --- | --- | --- |
| PAD gate | 0.0591 | 0.0661 | 0.3529 | 0.6328 | 91.47% | 77.81% |
| ISIC image | 0.0762 | 0.0442 | 0.5157 | 1.1227 | 94.38% | 63.10% |
| ISIC gate | 0.1014 | 0.1025 | 0.5651 | 1.2829 | 93.26% | 62.65% |
| Binary | 0.0381 | 0.0306 | 0.1339 | 0.2250 | 89.79% | 94.54% |

Temperature was learned from validation only. Thirty dropout passes yielded mean probabilities, variance and entropy. Retention uses a validation 90th-percentile entropy threshold. For the selected PAD model NLL improved slightly but ECE and Brier worsened. The reported retained accuracy excludes rejected images.

### Patient-level prediction sets

A separate fixed eight-epoch head used 1,148 training photos. It reserved 181 training patients for calibration and used the maximum true-label error per patient. At a 90% target, all recorded labels were covered for 200 of 206 test patients and 334 of 340 images. Mean set size was 2.13, with 123 singletons. This does not mean 97.09% top-class accuracy.

Six patient-grouped development folds gave mean accuracy .7534, macro F1 .6423 and AUROC .9256. These development estimates share training data and exclude original test patients.

## Explanations and efficiency

### Does the map depend on the learned classifier?

| Run | Method | Valid | Flip IoU | Random-head IoU |
| --- | --- | --- | --- | --- |
| PAD gate | Grad-CAM | 16 | 0.7765 | 0.0121 |
| PAD gate | Grad-CAM++ | 16 | 0.8921 | 0.8769 |
| ISIC image | Grad-CAM | 16 | 0.6763 | 0.0287 |
| ISIC image | Grad-CAM++ | 16 | 0.8462 | 0.8065 |
| ISIC gate | Grad-CAM | 16 | 0.6094 | 0.0000 |
| ISIC gate | Grad-CAM++ | 16 | 0.8468 | 0.8279 |
| Binary image | Grad-CAM | 16 | 0.6465 | 0.0000 |
| Binary image | Grad-CAM++ | 16 | 0.7896 | 0.7251 |

Sixteen test images per model were sampled without filtering for correctness. PAD used unique patients. Both ISIC models used the same images. Regions were positive pixels at or above the 90th percentile. We reversed the horizontal flip and held the target class fixed. Each entry is median intersection over union.

Grad-CAM++ retained high overlap after randomizing the final layer. This is a failed class-specific sanity check. No map is a lesion segmentation or proof of a correct diagnosis.

Permutation SHAP used 64 orders with an all-missing reference. Among the 16 PAD examples, the mean absolute age contribution to the top-class probability was .117. Among the 12 ISIC samples with recorded sex it was .107 for that field. These sample-specific associations are not causal effects.

### CPU evaluation

The 34 recorded training calls totaled 1,373.22 seconds. Cache misses were included when incurred inside the calls. The selected PAD run recorded 11.47 seconds and eight epochs. Stored inference timing of .0151 ms per image measures the batched head only. It excludes file decoding, the image encoder, repeated dropout and report generation.

Dynamic int8 quantization reduced the head state from 600,191 to 158,119 bytes. At a validation batch size of 347, median latency across 30 timed calls changed from .00473 to .00587 ms per image. The smaller head was slower. No checkpoint was replaced.

The earlier unfamiliar-input check flagged both unrelated sample photographs. Two examples cannot establish sensitivity for unknown inputs.

## Checkpoint ledger  /  1

| Evaluation ID | n | Accuracy | F1 | AUROC | ECE |
| --- | --- | --- | --- | --- | --- |
| combined_efficientnet_image_full_42 | 258 | 92.25% | 0.8860 | 0.9761 | 0.0430 |
| combined_efficientnet_image_small_42 | 16 | 87.50% | 0.8730 | 0.8281 | 0.1423 |
| external_efficientnet_image_full_42 | 53 | 71.70% | 0.6801 | 0.8159 | 0.1336 |
| external_efficientnet_image_full_42_source | 205 | 92.68% | 0.8846 | 0.9664 | 0.0519 |
| external_efficientnet_image_full_42_shift | 53 | 75.47% | 0.6140 | 0.8784 | 0.1915 |
| external_efficientnet_image_small_42 | 16 | 81.25% | 0.8118 | 0.9062 | 0.1285 |
| isic_efficientnet_image_full_42 | 89 | 62.92% | 0.5525 | 0.8503 | 0.0442 |
| isic_efficientnet_image_small_42 | 49 | 44.90% | 0.3798 | 0.8074 | 0.1784 |
| isic_efficientnet_quality_full_42 | 89 | 60.67% | 0.5457 | 0.8336 | 0.1025 |
| isic_efficientnet_quality_small_42 | 49 | 55.10% | 0.4825 | 0.8029 | 0.1767 |
| mel_efficientnet_image_full_42 | 999 | 91.19% | 0.9118 | 0.9690 | 0.0306 |
| mel_efficientnet_image_small_42 | 16 | 93.75% | 0.9373 | 0.9531 | 0.1170 |
| pad_efficientnet_attention_full_42 | 340 | 70.29% | 0.6445 | 0.9396 | 0.0745 |
| pad_efficientnet_attention_full_43 | 340 | 71.76% | 0.5879 | 0.9397 | 0.0704 |
| pad_efficientnet_attention_full_44 | 340 | 71.18% | 0.6593 | 0.9320 | 0.0447 |
| pad_efficientnet_clinical_full_42 | 340 | 72.65% | 0.5911 | 0.9256 | 0.0464 |
| pad_efficientnet_clinical_full_43 | 340 | 72.35% | 0.6061 | 0.9271 | 0.0376 |
| pad_efficientnet_clinical_full_44 | 340 | 72.94% | 0.5817 | 0.9256 | 0.0526 |
| pad_efficientnet_concat_full_42 | 340 | 76.76% | 0.7009 | 0.9512 | 0.0409 |
| pad_efficientnet_concat_full_43 | 340 | 75.59% | 0.6627 | 0.9429 | 0.0465 |
| pad_efficientnet_concat_full_44 | 340 | 75.59% | 0.6772 | 0.9462 | 0.0412 |
| pad_efficientnet_gate_full_42 | 340 | 75.88% | 0.6881 | 0.9446 | 0.0355 |
| pad_efficientnet_gate_full_43 | 340 | 71.76% | 0.6875 | 0.9392 | 0.0502 |

Full and small indicate training budget. The last seed number identifies a training run. The suffix all_test reuses the small head on all 340 PAD test photos. It includes the original 45 pilot images. Source and shift reuse the same PAD binary head. Matched rows reuse legacy models.

Smoke and tune4 rows are engineering checks, excluded from ranking. The two tune4 heads received four training photos each. Their epoch histories were not saved. Legacy rows report raw probability calibration. See MASTER_RESULTS.csv for every checkpoint path and evidence file.

## Checkpoint ledger  /  2

| Evaluation ID | n | Accuracy | F1 | AUROC | ECE |
| --- | --- | --- | --- | --- | --- |
| pad_efficientnet_gate_full_44 | 340 | 74.41% | 0.6784 | 0.9417 | 0.0638 |
| pad_efficientnet_image_full_42 | 340 | 64.41% | 0.5565 | 0.8769 | 0.0443 |
| pad_efficientnet_image_full_43 | 340 | 60.88% | 0.5712 | 0.8774 | 0.0620 |
| pad_efficientnet_image_full_44 | 340 | 60.00% | 0.4777 | 0.8738 | 0.0789 |
| pad_efficientnet_image_small_42 | 45 | 42.22% | 0.3820 | 0.8478 | 0.1159 |
| pad_efficientnet_image_small_42_all_test | 340 | 42.94% | 0.3722 | 0.8223 | 0.0465 |
| pad_efficientnet_missing_full_42 | 340 | 75.29% | 0.6995 | 0.9430 | 0.0390 |
| pad_efficientnet_missing_full_43 | 340 | 77.06% | 0.7197 | 0.9375 | 0.0684 |
| pad_efficientnet_missing_full_44 | 340 | 74.71% | 0.6612 | 0.9405 | 0.0539 |
| pad_efficientnet_quality_full_42 | 340 | 75.29% | 0.6995 | 0.9430 | 0.0391 |
| pad_efficientnet_quality_full_43 | 340 | 77.06% | 0.7197 | 0.9375 | 0.0661 |
| pad_efficientnet_quality_full_44 | 340 | 74.71% | 0.6612 | 0.9405 | 0.0540 |
| pad_efficientnet_quality_smoke_42_aug | 6 | 33.33% | 0.2222 | 0.7000 | 0.0778 |
| pad_resnet_image_small_42 | 45 | 48.89% | 0.4735 | 0.8375 | 0.0760 |
| pad_resnet_image_small_42_all_test | 340 | 51.47% | 0.4534 | 0.8272 | 0.0874 |
| pad_vit_image_small_42 | 45 | 51.11% | 0.4911 | 0.8690 | 0.0967 |
| pad_vit_image_small_42_all_test | 340 | 52.94% | 0.4492 | 0.8405 | 0.0438 |
| legacy_mlp_original | 346 | 73.12% | 0.6286 | 0.9206 | 0.0497 |
| legacy_mlp_matched | 340 | 73.24% | 0.6299 | 0.9210 | 0.0475 |
| legacy_vit_original | 346 | 28.32% | 0.0930 | 0.5803 | 0.0779 |
| legacy_vit_matched | 340 | 28.24% | 0.0932 | 0.5814 | 0.0771 |
| tune4_efficientnet | 45 | 42.22% | 0.3834 | 0.8445 | 0.1163 |
| tune4_resnet | 45 | 51.11% | 0.4975 | 0.8336 | 0.1352 |

Full and small indicate training budget. The last seed number identifies a training run. The suffix all_test reuses the small head on all 340 PAD test photos. It includes the original 45 pilot images. Source and shift reuse the same PAD binary head. Matched rows reuse legacy models.

Smoke and tune4 rows are engineering checks, excluded from ranking. The two tune4 heads received four training photos each. Their epoch histories were not saved. Legacy rows report raw probability calibration. See MASTER_RESULTS.csv for every checkpoint path and evidence file.

## Audit trail and open work

### Historical completion before GitHub synchronization

At the initial audit, 41 of 50 equally weighted checks passed (82%). The score covers the wider research and release scope. It is a transparent checklist estimate, not a measure of model correctness. See the [updated checklist](../PROJECT_STATUS.md) for current progress.

| Module | Passed | Completion |
| --- | --- | --- |
| Data integrity and integration | 7 / 8 | 87.5% |
| Models and experiments | 8 / 10 | 80% |
| Evaluation and diagnostics | 10 / 10 | 100% |
| Research reliability | 8 / 10 | 80% |
| Research reporting | 6 / 7 | 85.7% |
| Repository and release | 2 / 5 | 40% |

### Pending or unsupported results

No trusted binary patient linkage, segmentation masks, aligned DermaCalibra predictions or ninth-class test examples were available. Obtain authorized identifiers, validated masks, identical case lists and adjudicated labels before attempting those comparisons.

The earlier cross-attention prototype and the measured quality gate are distinct. A trained adaptive cross-attention ablation and full-size ResNet50 and ViT training comparisons require separate experiments. No new training was started. The paper draft, remote CI and versioned release remain outside this evaluation.

One archived notebook retains a missing-variable assertion. The documented replacement and current master are separate. The master ran in its default evaluation mode. The earlier 20-test pass is from results/release-tests.log, not a new training replay.

[Audit snapshot](../PROJECT_STATUS.md) · [Notebook](../notebooks/DermaFusionX_Master.ipynb) · [DermaCalibra](https://doi.org/10.3390/diagnostics16040630)
