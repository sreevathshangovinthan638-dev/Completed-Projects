# DermaFusion-X · S49

**Explainable Multimodal Deep Learning System for Early Skin Cancer Detection and Malignancy Risk Prediction**

[Master notebook](notebooks/DermaFusionX_Master.ipynb) · [Project guide](MASTER_PROJECT.md) · [Python entry point](DermaFusionX_Master.py) · [Status](PROJECT_STATUS.md) · [Results](docs/EXPERIMENT_RESULTS.md) · [Run log](docs/RUNS.md)

G. Sreevathshan · PSG College of Arts & Science, Coimbatore

This Jupyter project asks how much clinical information helps classify skin lesion photographs and how the model behaves when fields go missing. Six-class PAD classification and binary experiments answer separate questions. No clinical validation or screening benefit has been established.

## What we measured

On 340 held-out PAD photographs from 206 patients, the quality-aware gate averaged **75.69% accuracy and 0.6935 macro F1** across three seeds. The image-only EfficientNetB0 head averaged 61.76% and 0.5351. The missing-aware gate achieved the same test accuracy and macro F1 as the quality-aware variant. The validation-selected checkpoint identified just 9 of 40 SCC cases. Only five melanoma images were in this test split.

```mermaid
flowchart LR
  A[Photo] --> B[EfficientNetB0 / ResNet50 / ViT-Tiny]
  C[Clinical fields] --> D[Mask + MLP]
  A --> Q[Quality checks]
  B --> F[Learned gate]
  D --> F
  Q --> F
  F --> G[Task-specific head]
  G --> H[Temperature + dropout]
  H --> I[Notebook and local PDF]
```

The full binary experiment scored **91.19% on 999 images** against supplied folder labels. It missed 59 of 500 malignant labels. Patient independence is unverifiable in this source. The eight-class ISIC image model achieved 62.92% on 89 images. See the [run log](docs/RUNS.md) for the full comparison.

## Reliability

[Methods and results](docs/RELIABILITY.md) · [Model card](docs/MODEL_CARD.md) · [Data card](DATA_CARD.md)

| Question | Observed result |
|---|---|
| How consistent was performance across six patient-grouped development folds? | Mean macro F1 .6423, SD .0494 |
| How often did prediction sets include the correct labels for every photo of a test patient? | 200 of 206 patients, with 2.13 labels per photo on average |
| How much did the seed 42 quality gate change accuracy versus the image-only model? | +10.88 percentage points, paired patient bootstrap 95% interval +5.98 to +15.76 |
| Did heatmaps depend on the trained classifier? | Grad-CAM++ retained .881 median overlap with a randomized head. Interpret cautiously. |

## Data

| Local collection | Raw | Eligible | Clinical fields available among eligible |
|---|---:|---:|---:|
| PAD-UFES-20 | 2,298 | 2,128 | 2,128 |
| ISIC nine folders | 2,357 | 1,817 | 1,450 |
| Melanoma binary folders | 10,605 | 10,460 | 0 |

The ISIC analysis supports eight diagnoses after exclusions. See [data preparation](docs/DATASET_REPORT.md) for source links and local prerequisites. Private images, records, weights, notebooks with patient outputs and generated PDFs stay off GitHub.

## Start locally

Use Python 3.11 in a virtual environment. From this directory run the following after restoring the [local data and split files](docs/USER_GUIDE.md).

```bash
python -m pip install -r requirements.txt
python DermaFusionX_Master.py --mode audit
python DermaFusionX_Master.py --mode metadata
python DermaFusionX_Master.py --mode preprocess --refresh
python DermaFusionX_Master.py --mode train --budget full --resume
python DermaFusionX_Master.py --mode evaluate --budget full
python DermaFusionX_Master.py --mode verify
```

Use the notebook in VS Code or Jupyter. Long operations default to off there. The CLI defaults to a small PAD training budget. See [experiments](MASTER_PROJECT.md) for how to reproduce the comparison.

## Research context

[DermaCalibra](https://doi.org/10.3390/diagnostics16040630) motivated the uncertainty and fusion analysis. [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) and the [ISIC challenge archive](https://challenge.isic-archive.com/data/) provide the principal reference datasets. See the [release review](PUBLIC_RELEASE_CHECKLIST.md) before redistributing any materials.

## License

The original DermaFusion-X source code is licensed under the [Apache License 2.0](LICENSE). This grant does not cover clinical records, images, pretrained weights, third-party software, publications or separate collections. See [release notes](PUBLIC_RELEASE_CHECKLIST.md).

### Offline demonstration and final evaluation

[Demo instructions and 22 functional checks](docs/FINAL_DEMO.md) · [Aggregate results for 46 evaluations](docs/FINAL_RESULTS_REPORT.md)

The selected PAD checkpoint classified 262 of 340 test images correctly (77.06%). The demo abstained on all four examples with incorrect top labels. The demo repeats images and deliberately includes difficult cases, so its test count cannot measure accuracy. Weights, photographs and individual predictions stay local.

The [full ViT follow-up](docs/VIT_FOLLOWUP.md) adds a separate 35th benchmark run. The frozen ViT-Tiny image head classified 207 of 340 PAD test images correctly (60.88%).
