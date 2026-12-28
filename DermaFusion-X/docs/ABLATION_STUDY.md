# Controlled PAD comparisons

Means over seeds 42–44 on the same 340 test images. Selection uses the validation column.

| Head | Validation macro F1 | Accuracy | Macro F1 | Raw ECE | Scaled ECE |
|---|---:|---:|---:|---:|---:|
| Image | .5512 | .6176 | .5351 | .1116 | .0617 |
| Clinical | .5547 | .7265 | .5929 | .0402 | .0455 |
| Concatenation | .6809 | .7598 | .6802 | .0491 | .0429 |
| Attention | .6763 | .7108 | .6305 | .1272 | .0632 |
| Gate | .6729 | .7402 | .6847 | .1031 | .0498 |
| Gate with modality dropout | .7055 | .7569 | .6935 | .0603 | .0538 |
| Gate with dropout and quality | .7059 | .7569 | .6935 | .0603 | .0530 |

For the quality model, sample SD across seeds was .0122 for accuracy and .0297 for test macro F1. The quality input did not change mean test macro F1 versus the missing-aware gate. Removing all clinical data reduced mean accuracy to .6020. Concatenation had the highest mean accuracy. These estimates share test cases.

For the selected quality checkpoint, entropy-based selection retained 91.47% and achieved 77.81% accuracy on retained images using MC means. Single-pass calibration changed ECE from .0591 to .0661, Brier from .3523 to .3529 and negative log likelihood from .6347 to .6328. Calibration effects differ by metric and seed.

In the seed 42 paired 32-image robustness exercise, clean accuracy was .7188, noise .5000, brightness .6875, contrast .6875 and blur .6250. The perturbation study is descriptive. A separate fixed contrast enhancement check applied CLAHE to the lightness channel of 108 flagged seed 43 test inputs while keeping the original quality features. Twelve predictions changed. Overall accuracy moved from 262/340 to 263/340. The experiment does not justify automatic correction.
