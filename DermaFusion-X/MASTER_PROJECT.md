# DermaFusion-X research guide

[Overview](README.md) · [Master notebook](notebooks/DermaFusionX_Master.ipynb) · [CLI](DermaFusionX_Master.py) · [Run guide](docs/USER_GUIDE.md) · [Results](docs/EXPERIMENT_RESULTS.md)

**S49 · G. Sreevathshan**
III B.Sc. Computer Science with Data Analytics, PSG College of Arts & Science, Coimbatore

## Research question

How does adding real clinical information change lesion classification on a fixed patient split, and what happens when that information disappears? The project title describes a research objective. The experiments measure retrospective label classification. They cannot determine earlier detection, clinical benefit or future cancer risk.

## Background and design

| Study | Relevant evidence | Decision in this project |
|---|---|---|
| [Wang et al., DermaCalibra](https://doi.org/10.3390/diagnostics16040630) | Dynamic modulation, cross-attention and Bayesian uncertainty on PAD | Compare simpler heads on frozen features and score uncertainty after training. This is an independent design. |
| [PAD-UFES-20 descriptor](https://www.sciencedirect.com/science/article/pii/S235234092031115X) | Smartphone images linked to patient data | Preserve patient partitions and test incomplete records. |
| [Multimodal fusion with smartphone metadata](https://pmc.ncbi.nlm.nih.gov/articles/PMC9577400/) | Image and metadata interactions in PAD | Include concatenation and attention as controls before interpreting a gate. |
| [Tschandl et al., HAM10000](https://www.nature.com/articles/sdata2018161) | Multi-source dermoscopic images and lesion identifiers | Check lesion repeats and avoid counting a second archive match as a new patient. |
| [SIIM-ISIC patient-centric dataset](https://doi.org/10.1038/s41597-021-00815-z) | Multiple images can belong to the same person | Require direct identifiers. The local binary folder names do not establish SIIM provenance. |

The original lessons compared a PAD ViT with a clinical MLP. The new analysis separates source-specific classification from a restricted binary transfer test. It measures the effect of removing age or all metadata and tests a quality signal while holding splits fixed. Differences in exclusions and diagnostics prevent direct comparison with published scores. This project makes no novelty claim.

## Reproducible workflow

```mermaid
flowchart TD
  S[Authorized source images] --> I[Decode and hash]
  M[Official metadata] --> J[Exact ID join]
  I --> J
  J --> V[Reject label conflicts and split collisions]
  V --> T[Training rows]
  V --> W[Validation rows]
  V --> E[Held-out test]
  T --> P[Train-only imputation and encoding]
  P --> H[Fit task head]
  W --> B[Checkpoint by macro F1]
  H --> B
  B --> C[Validation temperature and thresholds]
  C --> R[Evaluation]
  E --> R
```

See [data sources and exclusions](docs/DATASET_REPORT.md) and [the schema](docs/DATA_DICTIONARY.md). The version is the SHA-256 digest of the private master CSV. Cached embeddings are keyed by image content and encoder. Use the pinned versions and move the cache aside before changing weights or normalization. Each encoder uses a 224 × 224 input. The CNNs use ImageNet mean and scale. ViT-Tiny uses 0.5 centering and scale.

The [model card](docs/MODEL_CARD.md) describes the branches. The training loop uses AdamW, gradient clipping, inverse square-root class frequency, a learning-rate plateau schedule and early stopping. Optional augmentation uses a seeded rotation, flip and mild brightness and contrast changes on training images. The primary comparison leaves augmentation off. Class weighting avoids duplicating rare records.

```mermaid
flowchart LR
  L[Class logit] --> G[Grad-CAM and Grad-CAM++ or ViT input gradient]
  F[Recorded fields] --> P[Permutation SHAP]
  V[Validation logits] --> T[Temperature]
  T --> U[MC dropout and rejection]
  G --> D[Private report]
  P --> D
  U --> D
```

## Running the project

Read [setup and commands](docs/USER_GUIDE.md) before opening the notebook. It contains 44 sections and runs in read-only analysis mode by default apart from creating local output directories. [Status](PROJECT_STATUS.md) distinguishes measured work from pending work. The original [PAD lessons](notebooks/01_PAD_Documented.ipynb), [transfer prototype](notebooks/02_DermaFusion_X.ipynb) and [initial proposal](reports/Methodology.md) remain for reference. Their historical splits must not be pooled with the master study.

## Evidence and next steps

- [Training procedure](docs/TRAINING_REPORT.md) and [ablation](docs/ABLATION_STUDY.md)
- [Subgroup findings](docs/FAIRNESS_REPORT.md), [limitations](docs/RESEARCH_LIMITATIONS.md) and [tests](docs/TESTING_REPORT.md)
- [Development repository](https://github.com/sreevathshangovinthan638-dev/Completed-Projects) and [release checklist](PUBLIC_RELEASE_CHECKLIST.md)

The main deliverables are a traceable manifest, a controlled fusion comparison and a local report with abstention. The next experiment should review SCC errors, recruit independent paired examples and assess uncertainty thresholds on new sites before any proposed clinical use.

## Reliability extension

See the [patient-wise study](docs/RELIABILITY.md) for six-fold evaluation, split conformal sets, paired statistics and explanation sanity checks. The additional conformal fit is separate from dashboard inference. Grad-CAM++ showed weak sensitivity to classifier randomization.

### Offline demonstration and final evaluation

[Demo instructions and 22 functional checks](docs/FINAL_DEMO.md) · [Aggregate results for 46 evaluations](docs/FINAL_RESULTS_REPORT.md)

The selected PAD checkpoint classified 262 of 340 test images correctly (77.06%). The demo abstained on all four examples with incorrect top labels. The demo repeats images and deliberately includes difficult cases, so its test count cannot measure accuracy. Weights, photographs and individual predictions stay local.

The [full ViT follow-up](docs/VIT_FOLLOWUP.md) adds a separate 35th benchmark run. The frozen ViT-Tiny image head classified 207 of 340 PAD test images correctly (60.88%).
