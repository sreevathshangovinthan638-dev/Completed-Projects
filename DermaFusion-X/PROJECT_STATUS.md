# Project status · S49

**34 measured runs completed. Twelve tests passed.** The master files are in the private Completed-Projects repository on main. The project uses Apache-2.0 for original code.

## Acceptance review

36 of 40 items in the supplied Phase 35 checklist are verified at the stated experimental scope (90% by item count). This is a deliverable count. It does not measure clinical readiness, model accuracy or the fraction of possible research completed.

| Checklist items | Evidence |
|---|---|
| 1–9 · Audit through preprocessing | [Audit](PROJECT_AUDIT.md), [14,405 eligible files](docs/DATASET_REPORT.md), [schema](docs/DATA_DICTIONARY.md) |
| 10–16 · Models and compatible transfer | [Training](docs/TRAINING_REPORT.md) and [34 runs](docs/RUNS.md). ResNet50 and ViT use small cohorts with frozen encoders. |
| 17–22 · Explanations, uncertainty, calibration and experimental unfamiliar-input checks | [Model card](docs/MODEL_CARD.md) and [results](docs/EXPERIMENT_RESULTS.md). Only two unrelated photographs were checked. |
| 23–26 · Ablation, fairness, robustness and tracking | [Ablation](docs/ABLATION_STUDY.md) and [subgroups](docs/FAIRNESS_REPORT.md) |
| 27–33 · Notebook, reports, master files, tests and README | [Master notebook](notebooks/DermaFusionX_Master.ipynb), [CLI](DermaFusionX_Master.py), [guide](MASTER_PROJECT.md), [tests](docs/TESTING_REPORT.md) and [overview](README.md) |
| 34–36 · Private GitHub | History and staged files reviewed. Remote master file hashes verified. |
| 37–40 · Public release | [Checklist](PUBLIC_RELEASE_CHECKLIST.md) prepared. Final release authorization and anonymous access checks remain open. |

## Boundaries

The Harvard endpoint returned 403. The expanded HAM collection was retrieved through ISIC. The binary source lacks patient links. No clinical validation, ninth eligible ISIC category or full fine-tuning comparison is claimed. See [next steps](IMPLEMENTATION_ROADMAP.md).
