# DermaFusion-X · verified project status

**S49 · G. Sreevathshan · 28 December 2026, local workstation audit**

**82% under the 50-check rubric below (41 passed, 9 open).** This is an audit estimate for the broader research and release scope. No official percentage or weights were supplied. Each enumerated check counts once. A diagnostic counts only as a diagnostic. A proposal, unexecuted script or unavailable result receives zero. This differs from the older 40-item checklist. Neither measure is medical readiness.

[Aggregate results](docs/FINAL_RESULTS_REPORT.md) · [Demo](docs/FINAL_DEMO.md) · [Notebook](notebooks/DermaFusionX_Master.ipynb)

This dated audit predates the GitHub update and offline demonstration. Local evidence paths refer to files excluded from Git.

## Acceptance criteria

| Module | Verified | Completion | Evidence |
|---|---:|---:|---|
| Data and integration | 7/8 | 87.5% | Inventory (`results/dataset_analysis/inventory.csv`), [data audit](docs/DATASET_REPORT.md) |
| Models and experiments | 8/10 | 80% | [Run records](docs/RUNS.md), checkpoint ledger (`results/MASTER_RESULTS.csv`) |
| Evaluation and diagnostics | 10/10 | 100% | Report (`results/FINAL_RESULTS_REPORT.md`), curves (`results/final_analysis/charts/`) |
| Research reliability | 8/10 | 80% | [Study](docs/RELIABILITY.md), diagnostics (`results/final_analysis/`) |
| Research reporting | 6/7 | 85.7% | [Notebook](notebooks/DermaFusionX_Master.ipynb), [CLI](DermaFusionX_Master.py) |
| Repository and release | 2/5 | 40% | [Remote](https://github.com/sreevathshangovinthan638-dev/Completed-Projects), local candidate and release checklist |
| Total | 41/50 | 82% | Sum of checks, not an average of the module percentages |

### Data and integration

- [x] 01 · Reconcile all 15,260 paths against the three canonical image folders.
- [x] 02 · Decode every image and match recorded dimensions and SHA-256. Zero failures.
- [x] 03 · Retain source labels, missing values and exclusions in the master manifest.
- [x] 04 · Check exact duplicates and perceptual candidates. There are 194 extra exact copies.
- [x] 05 · Verify PAD clinical joins. All 2,298 patient IDs and diagnoses matched their source rows.
- [x] 06 · Verify ISIC exact-ID joins. All 1,860 matches agreed on age, sex and anatomical site with the 2019 table. Of these, 1,838 had at least one usable field before exclusions.
- [x] 07 · Check overlap across the eligible splits. Zero shared recorded patient, lesion, image, byte hash or perceptual hash groups were found across partitions.
- [ ] 08 · Verify patient identity across external sources. Neither the ISIC folders nor binary collection has usable patient IDs. Obtain an authorized linkage table and rerun grouping. Do not infer IDs.

### Models and experiments

- [x] 09 · Replay the two historical PAD checkpoints on their original 346 photos and the retained 340.
- [x] 10 · Verify full PAD image and clinical heads.
- [x] 11 · Verify concatenation, attention and gating comparators.
- [x] 12 · Verify modality dropout, absent-clinical inference and quality-aware weighting.
- [x] 13 · Verify ISIC image and multimodal heads on the eight supported diagnoses.
- [x] 14 · Verify the binary image classifier against all 999 eligible held-out labels.
- [x] 15 · Verify the pooled four-diagnosis binary experiment.
- [x] 16 · Score all three small-budget image heads on the same 340 PAD photos.
- [ ] 17 · Complete full-budget ResNet50 and ViT comparisons. Current heads saw 180 training images. A larger test set does not change their fit. A separate training budget is required.
- [ ] 18 · Demonstrate a trained adaptive cross-attention variant. The archived cross-attention prototype and the evaluated pooled-token attention and gating heads are distinct. Agree on the protocol with the guide before adding a model.

### Evaluation and diagnostics

- [x] 19 · Reproduce all 34 benchmark accuracy and confusion records from the saved heads.
- [x] 20 · Calculate macro precision, recall, F1 and one-vs-rest specificity.
- [x] 21 · Verify AUROC, average precision and ROC curves.
- [x] 22 · Plot existing training and validation accuracy and loss histories.
- [x] 23 · Check raw and scaled calibration, ECE, Brier and negative log likelihood for the benchmarks.
- [x] 24 · Verify MC entropy, retained coverage, variance and selective accuracy evidence.
- [x] 25 · Compare the seven PAD configurations across three seeds.
- [x] 26 · Review demographic subgroup counts and suppressed small groups.
- [x] 27 · Inspect paired image perturbations and contrast adjustment.
- [x] 28 · Report CPU runtime, model size and batched inference timing.

### Research reliability

- [x] 29 · Check the separate split-conformal study with 181 calibration patients and 206 test patients.
- [x] 30 · Verify six patient-grouped development folds, without using the final test patients for fitting.
- [x] 31 · Calculate patient-clustered 95% bootstrap intervals.
- [x] 32 · Compute paired, patient-level exploratory tests on the aligned PAD cohort.
- [x] 33 · Check explanation stability and randomization across all three collections. Grad-CAM++ failed the intended sanity check. This check scores the evaluation, not the quality of the map.
- [x] 34 · Compare PAD source testing against ISIC transfer and training-only mean alignment. The shift increased accuracy but reduced macro F1.
- [x] 35 · Measure int8 head compression on validation data without replacing the original. It reduced bytes but did not improve speed.
- [x] 36 · Evaluate clinical permutation contributions with genuine fields where available.
- [ ] 37 · Validate lesion segmentation. No approved segmentation masks or validated segmentation model were located. Obtain a matched evaluation set before reporting overlap.
- [ ] 38 · Compare against DermaCalibra on exactly the same cases. Obtain the paper's case list, split, preprocessing and model or paired outputs. The published 383-photo results are context only.

### Reporting

- [x] 39 · Validate the master Python entry point and documented local execution.
- [x] 40 · Verify that every master notebook code cell has preceding Markdown and runs in the default mode.
- [x] 41 · Present a consolidated results dashboard inside the master notebook.
- [x] 42 · Generate four comparison CSVs with task and cohort distinctions.
- [x] 43 · Generate and inspect the Markdown and 11-page PDF with the per-run ledger.
- [x] 44 · Verify the prior test log and review limitations, model card and evidence links.
- [ ] 45 · Finalize the standalone research manuscript. The guide, results report and five-paper comparison exist. A submission-ready paper still needs a complete draft and author/guide review.

### GitHub and release

- [x] 46 · Verify clean public main, private original backup, Apache-2.0 and the prior history review.
- [x] 47 · Verify local citation, contribution and security files, data card, release checklist and synthetic test definitions in the development checkout.
- [ ] 48 · Synchronize the current research results and notebook with GitHub after privacy review. Publish only approved aggregate files and reviewed code. The master dataset and prediction arrays must remain private.
- [ ] 49 · Verify a successful hosted Actions run. There are no workflows or runs on the inspected remote.
- [ ] 50 · Publish a verified v1.0.0 tag and release after approval and CI. A local candidate ZIP is not a release.

## Verified results and provenance

| Dataset | Raw | Eligible | Train | Validation | Test | Eligible clinical rows |
|---|---:|---:|---:|---:|---:|---:|
| PAD-UFES-20 | 2,298 | 2,128 | 1,441 | 347 | 340 | 2,128 |
| ISIC | 2,357 | 1,817 | 1,453 | 275 | 89 | 1,450 |
| Binary folders | 10,605 | 10,460 | 8,033 | 1,428 | 999 | 0 |
| Total | 15,260 | 14,405 | 10,927 | 2,050 | 1,428 | 3,578 |

The retained aggregate split is in the local manifest (`datasets/master_dataset.csv`). Known overlap checks cannot rule out unrecorded patient repetition. The 2020 metadata tables had no filename matches. The HAM collection overlapped 1,512 rows, all already covered by ISIC 2019.

**Counting rule.** The 34 benchmark runs comprise 26 full and 8 small runs, including repeated seeds. These form 20 dataset, encoder, mode and budget configurations. Two additional legacy best models bring the benchmark and baseline total to 36. Including the separate smoke head and two four-photo tuning checks gives 39 evaluated checkpoint paths. Seven extra test/cohort views give 46 score rows. Never count the last, best, final copy, repeated test or cached feature as another trained architecture. The separate nine-output Keras pilot has validation only. Six CV fits and the conformal fit are summarized separately in the reliability study (`results/comparisons/reliability.json`).

**Primary model.** The validation-selected quality gate (`models/checkpoints/pad_efficientnet_quality_full_43/best.pt`) scored 262/340 (77.06%), macro F1 .7197 and balanced accuracy .6947. Its final-model copy had the same byte digest. The missing-aware gate tied on accuracy and macro F1. The matched clinical MLP scored 73.24%. The paired difference of +3.82 points had a 95% interval spanning zero. See the controlled comparison (`results/EXISTING_VS_PROPOSED.csv`).

**Other tasks.** The best observed ISIC test macro F1 was .5525 for image-only at 62.92% accuracy. The validation-selected ISIC gate reached 60.67%. Binary accuracy was 91.19% (911/999). The pooled binary model reached 92.25% (238/258), versus 71.70% on true source-to-target transfer. These scores must not be ranked across label spaces. All model IDs and their accuracy appear on PDF pages 9–10.

**Artifact accounting.** Under results/{metrics,dataset_analysis,comparisons,visualizations,final_analysis}, there are 133 CSV, 85 NPZ, 36 JSON and 100 PNG files. The six requested deliverables bring this defined set to 360 files. The 100 PNG figures include 35 earlier evaluation panels, 17 earlier visualizations, 46 new per-evaluation panels and two new comparisons. Counts exclude cached features, logs, helper programs, previews, old model-folder plots, predictions in PDF form and the release archive. The 46 panels include 44 with learning histories. Tuning checks have no epoch log, so the two panels show only ROC and confusion results.

**Failures and limitations.** The archived 01_Dataset_Analysis.ipynb contains a missing-variable AssertionError at cell index 110. Use the documented notebook in order. Earlier test failures were repaired before the recorded 20-test pass (`results/release-tests.log`). This audit executed the master notebook in default mode rather than rerunning training tests. Harvard returned 403 for the original archive. The authorized alternate HAM collection is distinct. ISIC has no eligible ninth-class support. The nine-class pilot achieved 12.5% validation accuracy on 16 cases. Resolve label conflicts and acquire held-out support before a nine-class claim. Grad-CAM++ remained similar to a randomized classifier. Validate against expert masks before trusting localization. The model detected only 9/40 SCC photos, and no clinical validation was performed.

**Repository snapshot before publication.** Public [main](https://github.com/sreevathshangovinthan638-dev/Completed-Projects) was at 103fa87. The local development checkout was one commit ahead at dbdb083. The original backup remained private. Local results work did not publish anything or change visibility. The old proposal in reports/Methodology.md predates the current audited splits.

## Reproduce the evaluation locally

Run from the original project root with the trusted local virtual environment and previously saved inputs. Do not upload any per-example arrays.

```text
python -m src.result_inference legacy
python -m src.result_inference tuned
python -m src.results_audit
python -m src.results_diagnostics
python -m src.result_charts
python -m src.final_report
python DermaFusionX_Master.py --mode verify
```

The first two commands load the legacy and tuned checkpoints. The remaining evaluation modules read the existing benchmark files. The final report is a snapshot of the verified cohort and includes manually interpreted values, so review narrative statements if the underlying study changes. The CLI reliability mode refits heads and is unnecessary for viewing this dashboard. No new training was run for this assessment.
