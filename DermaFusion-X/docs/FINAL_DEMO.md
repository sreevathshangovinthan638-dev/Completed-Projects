# DermaFusion-X | System test report

2026-12-28T07:11

**Aggregate research checks. No clinical validation.**

22 passed   /   0 failed   /   4 incorrect top labels before abstention

No functional failures.

Incorrect top labels occurred in No metadata, High entropy, Low quality, ISIC. The system abstained on 4 of these 4 cases. Cases repeat images and deliberately stress the model. Do not infer accuracy from this set.

Only the binary head estimates the malignant label (BCC, SCC or MEL versus NEV). Its validation temperature is 1.1530. The score is specific to this research task.

Confidence is the highest temperature-scaled score. Entropy uses 30 dropout passes. Poor quality, high entropy or an unfamiliar input triggers abstention and referral for professional review. Rejected files receive no score.

Pending validation includes broader unrelated photos, external calibration and clinical safety. Two unrelated photos cannot establish reliable rejection. Grad-CAM++ previously showed weak sensitivity to classifier randomization. Heatmaps are exploratory.

## Test design

Use the first acceptable PAD test photo with all 14 matched fields. Repeat with age, sex and site, then without data. For stress cases use the first poor photo and the acceptable photo with highest recorded entropy.

Use the first acceptable ISIC test image and the first acceptable PAD example in the combined binary test split. Compare saved class probabilities within 0.0001 absolute tolerance. No training or threshold changes.

Derive temporary truncated and BMP files from the PAD image. Test unrelated photos from scikit-learn (china.jpg and flower.jpg). Python socket connections and Torch Hub downloads are blocked during inference.

## Checkpoints

- models/checkpoints/pad_efficientnet_quality_full_43/best.pt

- models/checkpoints/isic_efficientnet_image_full_42/best.pt

- models/checkpoints/combined_efficientnet_image_full_42/best.pt

## Checks

| Check | Outcome |
|---|---|
| Matched PAD score replay | PASS |
| Single image with matched data | PASS |
| Confidence and MC dropout | PASS |
| Heatmap rendering | PASS |
| Partial PAD | PASS |
| No metadata | PASS |
| Uncertainty referral | PASS |
| Corrupted rejection | PASS |
| Unsupported rejection | PASS |
| File type rejection | PASS |
| Mixed batch and ordering | PASS |
| Low quality referral | PASS |
| Metadata alignment guard | PASS |
| OOD flag on china | PASS |
| OOD flag on flower | PASS |
| ISIC score replay | PASS |
| ISIC label space | PASS |
| Binary score replay | PASS |
| Binary temperature scaling | PASS |
| Notebook button | PASS |
| Offline inference | PASS |
| Individual PDF reports | PASS |

## Reproduction

Open [Final Demonstration](../notebooks/DermaFusionX_Master.ipynb) after running the setup cell. The public checkout excludes all study data and weights. Use the original authorized environment with matching local checkpoints, preprocessing files, metrics, cached encoder and training features. Set PREPARE_OFFLINE to True once if the reference files are missing. Use only trusted local model files.

Choose a model and enter one local image path per line. Leave metadata blank or supply genuine matched PAD fields in order. Individual PDFs contain images. Keep all generated files private and clear notebook outputs before committing.


Run `python -m src.demo_tests` from the project root with the trusted local study files. See `DEMO_RESULTS.csv` for per-case outputs and relative PDF paths. Empty fields are unavailable or inapplicable. Keep individual PDFs and notebook outputs private.

The bundled [china](https://www.flickr.com/photos/danielbuechele/6061409035/) and [flower](https://www.flickr.com/photos/vultilion/6056698931/) photos are credited in sklearn/datasets/images/README.txt under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
