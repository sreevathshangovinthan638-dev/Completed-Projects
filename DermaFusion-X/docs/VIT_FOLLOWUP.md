# Full PAD ViT comparison

The new run adds one frozen-encoder experiment to the original 34-run snapshot. The primary multimodal checkpoint remains unchanged. Each entry uses the same six diagnoses and 340 test photographs from 206 patients.

| Model | Accuracy | Macro F1 | Balanced accuracy | Macro AUROC |
|---|---:|---:|---:|---:|
| ViT-Tiny image, seed 42 | 60.88% | 0.5172 | 53.01% | 0.8774 |
| EfficientNetB0 image, seed 42 | 64.41% | 0.5565 | 56.32% | 0.8769 |
| Quality gate, seed 42 | 75.29% | 0.6995 | 69.13% | 0.9430 |
| Quality gate, seed 43 | 77.06% | 0.7197 | 69.47% | 0.9375 |

The ViT classifier used 1,441 training and 347 validation images. It trained 19,302 parameters over 12 epochs in 177.8 seconds, including feature extraction with partial caching. Validation macro F1 peaked at 0.5930. Its 207 correct predictions included 5 of 40 SCC and 2 of 5 melanoma photographs. Scaled ECE was 0.0577 and Brier score was 0.5236.

The paired ViT minus EfficientNetB0 image accuracy difference was -3.53 percentage points. The 95% patient bootstrap interval was -8.64 to +1.61 points. The two-sided paired randomization test gave p = 0.2195 with 10,000 draws. The cohort has been inspected repeatedly. These estimates are exploratory.

## Reproduce locally

Run the following in the project root with the authorized version-matched study files. The first command loads a completed run if one exists. Otherwise it trains the classifier. The second evaluates it. The final command only replays four trusted heads and verifies their confusion matrices.

```shell
python DermaFusionX_Master.py --mode train --dataset pad --arch vit --fusion image --budget full --seed 42 --resume
python DermaFusionX_Master.py --mode evaluate --dataset pad --arch vit --fusion image --budget full --seed 42
python -m src.vit_followup
```

The Master Notebook displays results/VIT_FOLLOWUP.json when available. Keep the manifest, cached features and checkpoints local.

## DermaCalibra comparability

We matched 383 distinct filename stems from the [authors' test list](https://github.com/20002184/DermaCalibra/tree/3f5985705fb2f2102f1b0d005d49c86e398ba13a/PAD-UFES-20) to the PAD manifest after removing extensions and folding case. Of these, 249 were in training, 46 in validation, 36 excluded and 52 in testing. Filename matches alone do not verify identical pixels or patient identity. Testing the saved heads on all 383 images would contaminate the comparison. Paired predictions on a shared independent cohort remain unavailable. See the [published study](https://doi.org/10.3390/diagnostics16040630) for its evaluation protocol.
