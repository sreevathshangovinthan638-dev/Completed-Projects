# DermaFusion-X: Explainable Multimodal Skin Cancer Detection

## Proposed methodology for the first review

We propose sequential image transfer from ISIC to the binary melanoma collection and then to PAD-UFES-20. Each stage replaces the softmax classifier and retains the transformer weights from the preceding stage. The binary labels are benign and malignant. Their names alone do not establish histologic melanoma status. No label mapping across datasets is assumed.

The image branch resizes RGB images to 224 by 224 pixels and rescales once inside the model. It projects 196 nonoverlapping patches into 128 dimensions and applies four transformer blocks. Training uses batches of eight, inverse-frequency class weights, Adam, up to ten epochs per stage and validation-loss checkpoint selection. The proposed transfer order needs experimental evaluation.

Only PAD provides locally matched clinical records. The original patient partitions and saved clinical MLP are retained. The training partition determines numerical medians, scaling and category encoding. Missing indicators complete the 65 inputs. A projection of the frozen MLP embedding queries the frozen adapted ViT patch tokens through four attention heads. The classifier combines the attended vector, mean image embedding and clinical embedding. Attention maps are descriptive and need independent interpretation.

## Data audit

SHA-256 checks covered 15,260 images in datasets. No byte-identical file crossed dataset boundaries. Re-encoded copies, crops and shared patients may remain. The two additional top-level image folders were excluded. The external collections contain no linked clinical tables or verified patient identifiers in this archive. Their validation partitions use a stratified 15% sample of the cleaned training folders with seed 42. Test copies take priority over training duplicates.

| Collection | Original | Train | Validation | Test |
|---|---:|---:|---:|---:|
| PAD | 2298 | 1560 | 368 | 340 |
| ISIC | 2357 | 1653 | 292 | 100 |
| Binary | 10605 | 8146 | 1438 | 999 |

PAD has 15 repeated pairs, including 12 with inconsistent diagnoses. No patient or exact image crosses PAD partitions. All 30 repeated rows are excluded from new batch streams. Original training rows still determine preprocessing to preserve the saved MLP input mapping. The historical models saw the original training partition, so these comparisons are exploratory. Review pad_review.csv before definitive retraining.

ISIC excludes 310 rows with conflicting labels and two other copies. Only two seborrheic keratosis images remain, both in training. Seek independently verified additional cases before claiming nine-class performance. Interpret per-class scores alongside support and disregard unsupported aggregate scores in the detailed report. The binary set excludes 22 extra copies.

## Verification and limitations

The new models passed one-batch optimization checks using real inputs. The transfer chain passed a serialization test and the fusion attention tensor contained 196 weights per head. Keras warned about the original custom PatchEncoder build method during loading. The fusion save and reload check reproduced predictions within numerical tolerance. Full training and test evaluation remain pending. The original saved baseline scores refer to a different sample count. Compare on identical eligible PAD rows using the new evaluation cell. No clinical performance claim is made.

The original notebook contained ten exact repeated code cells. The documented edition marks repeats, replaces a hard-coded age with a real record, checks installed versions and redirects lesson exports. The early vit_model reference is guarded by a globals check. Both new notebooks passed syntax and notebook format checks. The historical lessons were not retrained end to end.
