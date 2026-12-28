# Training report

The main matrix comprises 21 full PAD runs and eight small comparisons. Three PAD seeds (42, 43, 44) used seven heads each, with no changes to the patient split. A single seed 42 supports all small and extended experiments.

| Parameter | Value |
|---|---|
| Encoders | EfficientNetB0, ResNet50 ImageNet V1, ViT-Tiny AugReg in21k fine-tuned on 1k |
| Resolution | 224 square |
| Optimizer | AdamW, initial learning rate 0.001 |
| Batch / epochs | 16, maximum 15 |
| Loss | Cross entropy weighted by square root of mean count over class count |
| Selection | Highest validation macro F1, patience five |
| Learning rate | Halve after plateau with patience two |
| Gradient norm | Clipped to one |
| Precision | CPU float32 |

The 29 recorded training calls took 394.67 seconds in total, including any cache misses inside the calls. Separate background feature extraction, downloads and evaluation are excluded. Elapsed times therefore cannot rank encoder speed. Across all 34 measured jobs, recorded calls totaled 1,373.22 seconds. The full binary run accounted for 750.33 seconds, including feature computation, and stopped at nine epochs. The selected seed 43 quality run used eight epochs and 11.47 seconds with cached features.

Runs save run.json, history.csv, best.pt, last.pt and prep.joblib under models/checkpoints. The last epoch stores optimizer, schedule and Torch random state for resumption. The final candidate is copied to models/final_models after verification. The encoder is retrieved separately. Clinical and image heads are independently fitted for each task.

The one-epoch augmented smoke run passed. Last-block tuning on four training and four validation inputs per CNN saved and reloaded weights. No full fine-tuning result is claimed.

## Manifest verification

All comparison runs use the same SHA-256 manifest version. A second build reproduced the same bytes.

d1a7250bea7aa16b330e5e268bd49dacbd60dc1742539ad3595294af79695962
