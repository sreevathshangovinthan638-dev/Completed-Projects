# Aggregate experiment log

The last number in a run name is the seed. Full and small are different budgets. Each checkpoint is stored locally under models/checkpoints followed by the run name. The training time includes cache misses inside a job and excludes prior feature extraction. Head latency excludes image decoding and encoding. See [training](TRAINING_REPORT.md) for settings.

## Training and selection

| run | train | val | test | epochs | seconds | validation_f1 | parameters | head_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| combined_efficientnet_image_full_42 | 1694 | 390 | 258 | 8 | 7.4060 | 0.8885 | 123362 | 0.0106 |
| combined_efficientnet_image_small_42 | 60 | 16 | 16 | 10 | 1.5150 | 1.0000 | 123362 | 0.2863 |
| external_efficientnet_image_full_42 | 824 | 222 | 53 | 7 | 3.9370 | 0.9357 | 123362 | 0.0329 |
| external_efficientnet_image_small_42 | 60 | 16 | 16 | 6 | 1.2500 | 0.9373 | 123362 | 0.0625 |
| isic_efficientnet_image_full_42 | 1453 | 275 | 89 | 8 | 208.2030 | 0.6738 | 123944 | 0.0218 |
| isic_efficientnet_image_small_42 | 240 | 64 | 49 | 7 | 3.4370 | 0.4749 | 123944 | 0.0439 |
| isic_efficientnet_quality_full_42 | 1453 | 275 | 89 | 8 | 8.6720 | 0.6951 | 146408 | 0.0335 |
| isic_efficientnet_quality_small_42 | 240 | 64 | 49 | 8 | 3.4680 | 0.5824 | 146312 | 0.0531 |
| mel_efficientnet_image_full_42 | 8033 | 1428 | 999 | 9 | 750.3280 | 0.9410 | 123362 | 0.0029 |
| mel_efficientnet_image_small_42 | 60 | 16 | 16 | 10 | 1.5470 | 0.8730 | 123362 | 0.0428 |
| pad_efficientnet_attention_full_42 | 1441 | 347 | 340 | 10 | 21.2970 | 0.6835 | 167526 | 0.0236 |
| pad_efficientnet_attention_full_43 | 1441 | 347 | 340 | 11 | 26.9840 | 0.6641 | 167526 | 0.0148 |
| pad_efficientnet_attention_full_44 | 1441 | 347 | 340 | 6 | 13.3900 | 0.6813 | 167526 | 0.0202 |
| pad_efficientnet_clinical_full_42 | 1441 | 347 | 340 | 9 | 9.0940 | 0.5487 | 7110 | 0.0726 |
| pad_efficientnet_clinical_full_43 | 1441 | 347 | 340 | 9 | 7.2500 | 0.5516 | 7110 | 0.0056 |
| pad_efficientnet_clinical_full_44 | 1441 | 347 | 340 | 10 | 7.4530 | 0.5637 | 7110 | 0.0060 |
| pad_efficientnet_concat_full_42 | 1441 | 347 | 340 | 9 | 13.1100 | 0.6515 | 130854 | 0.0124 |
| pad_efficientnet_concat_full_43 | 1441 | 347 | 340 | 8 | 10.1720 | 0.6943 | 130854 | 0.0145 |
| pad_efficientnet_concat_full_44 | 1441 | 347 | 340 | 8 | 10.8120 | 0.6969 | 130854 | 0.0155 |
| pad_efficientnet_gate_full_42 | 1441 | 347 | 340 | 11 | 17.2030 | 0.6683 | 148998 | 0.0126 |
| pad_efficientnet_gate_full_43 | 1441 | 347 | 340 | 10 | 14.7190 | 0.6813 | 148998 | 0.0156 |
| pad_efficientnet_gate_full_44 | 1441 | 347 | 340 | 10 | 12.3900 | 0.6692 | 148998 | 0.0149 |
| pad_efficientnet_image_full_42 | 1441 | 347 | 340 | 11 | 123.0310 | 0.5669 | 123750 | 0.0106 |
| pad_efficientnet_image_full_43 | 1441 | 347 | 340 | 9 | 8.3750 | 0.5405 | 123750 | 0.0094 |
| pad_efficientnet_image_full_44 | 1441 | 347 | 340 | 10 | 11.9380 | 0.5461 | 123750 | 0.0161 |
| pad_efficientnet_image_small_42 | 180 | 44 | 45 | 8 | 2.2820 | 0.4508 | 123750 | 0.0324 |
| pad_efficientnet_missing_full_42 | 1441 | 347 | 340 | 9 | 11.3590 | 0.6898 | 148998 | 0.0164 |
| pad_efficientnet_missing_full_43 | 1441 | 347 | 340 | 8 | 13.4530 | 0.7312 | 148998 | 0.0173 |
| pad_efficientnet_missing_full_44 | 1441 | 347 | 340 | 7 | 9.0470 | 0.6953 | 148998 | 0.0151 |
| pad_efficientnet_quality_full_42 | 1441 | 347 | 340 | 9 | 13.8130 | 0.6898 | 148998 | 0.0248 |
| pad_efficientnet_quality_full_43 | 1441 | 347 | 340 | 8 | 11.4690 | 0.7326 | 148998 | 0.0151 |
| pad_efficientnet_quality_full_44 | 1441 | 347 | 340 | 7 | 8.9370 | 0.6953 | 148998 | 0.0133 |
| pad_resnet_image_small_42 | 180 | 44 | 45 | 15 | 3.2810 | 0.5028 | 197478 | 0.1508 |
| pad_vit_image_small_42 | 180 | 44 | 45 | 15 | 2.5940 | 0.4790 | 19302 | 0.0186 |

## Held-out metrics

Precision, recall (sensitivity), specificity, F1, AUROC and average precision are macro averages. Recall here is balanced accuracy.

| run | accuracy | precision | recall | macro_f1 | specificity_macro | auroc_macro | auprc_macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined_efficientnet_image_full_42 | 0.9225 | 0.8965 | 0.8766 | 0.8860 | 0.8766 | 0.9761 | 0.9569 |
| combined_efficientnet_image_small_42 | 0.8750 | 0.9000 | 0.8750 | 0.8730 | 0.8750 | 0.8281 | 0.8067 |
| external_efficientnet_image_full_42 | 0.7170 | 0.6749 | 0.6909 | 0.6801 | 0.6909 | 0.8159 | 0.7900 |
| external_efficientnet_image_small_42 | 0.8125 | 0.8175 | 0.8125 | 0.8118 | 0.8125 | 0.9062 | 0.9195 |
| isic_efficientnet_image_full_42 | 0.6292 | 0.5716 | 0.5563 | 0.5525 | 0.9447 | 0.8503 | 0.5980 |
| isic_efficientnet_image_small_42 | 0.4490 | 0.4457 | 0.4313 | 0.3798 | 0.9204 | 0.8074 | 0.5329 |
| isic_efficientnet_quality_full_42 | 0.6067 | 0.5878 | 0.5578 | 0.5457 | 0.9423 | 0.8336 | 0.5895 |
| isic_efficientnet_quality_small_42 | 0.5510 | 0.5128 | 0.5094 | 0.4825 | 0.9350 | 0.8029 | 0.5302 |
| mel_efficientnet_image_full_42 | 0.9119 | 0.9134 | 0.9119 | 0.9118 | 0.9119 | 0.9690 | 0.9692 |
| mel_efficientnet_image_small_42 | 0.9375 | 0.9444 | 0.9375 | 0.9373 | 0.9375 | 0.9531 | 0.9593 |
| pad_efficientnet_attention_full_42 | 0.7029 | 0.6491 | 0.6433 | 0.6445 | 0.9338 | 0.9396 | 0.6994 |
| pad_efficientnet_attention_full_43 | 0.7176 | 0.6130 | 0.5821 | 0.5879 | 0.9375 | 0.9397 | 0.7121 |
| pad_efficientnet_attention_full_44 | 0.7118 | 0.6865 | 0.6484 | 0.6593 | 0.9390 | 0.9320 | 0.6890 |
| pad_efficientnet_clinical_full_42 | 0.7265 | 0.6158 | 0.5973 | 0.5911 | 0.9391 | 0.9256 | 0.6719 |
| pad_efficientnet_clinical_full_43 | 0.7235 | 0.6235 | 0.6130 | 0.6061 | 0.9382 | 0.9271 | 0.6785 |
| pad_efficientnet_clinical_full_44 | 0.7294 | 0.5900 | 0.5966 | 0.5817 | 0.9401 | 0.9256 | 0.6707 |
| pad_efficientnet_concat_full_42 | 0.7676 | 0.7290 | 0.6866 | 0.7009 | 0.9489 | 0.9512 | 0.7546 |
| pad_efficientnet_concat_full_43 | 0.7559 | 0.6999 | 0.6668 | 0.6627 | 0.9436 | 0.9429 | 0.7411 |
| pad_efficientnet_concat_full_44 | 0.7559 | 0.7015 | 0.6716 | 0.6772 | 0.9439 | 0.9462 | 0.7091 |
| pad_efficientnet_gate_full_42 | 0.7588 | 0.7231 | 0.6800 | 0.6881 | 0.9449 | 0.9446 | 0.7440 |
| pad_efficientnet_gate_full_43 | 0.7176 | 0.7362 | 0.6620 | 0.6875 | 0.9368 | 0.9392 | 0.7463 |
| pad_efficientnet_gate_full_44 | 0.7441 | 0.6858 | 0.6813 | 0.6784 | 0.9440 | 0.9417 | 0.7250 |
| pad_efficientnet_image_full_42 | 0.6441 | 0.5843 | 0.5632 | 0.5565 | 0.9170 | 0.8769 | 0.6143 |
| pad_efficientnet_image_full_43 | 0.6088 | 0.5952 | 0.5618 | 0.5712 | 0.9154 | 0.8774 | 0.6280 |
| pad_efficientnet_image_full_44 | 0.6000 | 0.4761 | 0.4877 | 0.4777 | 0.9106 | 0.8738 | 0.5664 |
| pad_efficientnet_image_small_42 | 0.4222 | 0.4979 | 0.4208 | 0.3820 | 0.8859 | 0.8478 | 0.5270 |
| pad_efficientnet_missing_full_42 | 0.7529 | 0.7276 | 0.6913 | 0.6995 | 0.9445 | 0.9430 | 0.7565 |
| pad_efficientnet_missing_full_43 | 0.7706 | 0.7980 | 0.6947 | 0.7197 | 0.9473 | 0.9375 | 0.7484 |
| pad_efficientnet_missing_full_44 | 0.7471 | 0.7460 | 0.6365 | 0.6612 | 0.9422 | 0.9405 | 0.7463 |
| pad_efficientnet_quality_full_42 | 0.7529 | 0.7276 | 0.6913 | 0.6995 | 0.9445 | 0.9430 | 0.7564 |
| pad_efficientnet_quality_full_43 | 0.7706 | 0.7980 | 0.6947 | 0.7197 | 0.9473 | 0.9375 | 0.7483 |
| pad_efficientnet_quality_full_44 | 0.7471 | 0.7460 | 0.6365 | 0.6612 | 0.9422 | 0.9405 | 0.7462 |
| pad_resnet_image_small_42 | 0.4889 | 0.5076 | 0.5083 | 0.4735 | 0.8981 | 0.8375 | 0.5371 |
| pad_vit_image_small_42 | 0.5111 | 0.5012 | 0.4917 | 0.4911 | 0.9023 | 0.8690 | 0.6240 |

## Calibration and uncertainty

Coverage uses the validation entropy threshold. Selective accuracy uses MC mean probabilities on the accepted subset.

| run | raw_ece | ece | brier | nll | coverage | selective_accuracy |
|---|---:|---:|---:|---:|---:|---:|
| combined_efficientnet_image_full_42 | 0.0307 | 0.0430 | 0.1117 | 0.1769 | 0.9341 | 0.9419 |
| combined_efficientnet_image_small_42 | 0.2225 | 0.1423 | 0.2709 | 2.0324 | 0.6875 | 0.8182 |
| external_efficientnet_image_full_42 | 0.0856 | 0.1336 | 0.3699 | 0.5787 | 0.6604 | 0.8571 |
| external_efficientnet_image_small_42 | 0.1824 | 0.1285 | 0.2603 | 0.5213 | 0.7500 | 0.9167 |
| isic_efficientnet_image_full_42 | 0.0762 | 0.0442 | 0.5157 | 1.1227 | 0.9438 | 0.6310 |
| isic_efficientnet_image_small_42 | 0.1068 | 0.1784 | 0.6842 | 1.5070 | 0.8571 | 0.5000 |
| isic_efficientnet_quality_full_42 | 0.1014 | 0.1025 | 0.5651 | 1.2829 | 0.9326 | 0.6265 |
| isic_efficientnet_quality_small_42 | 0.2010 | 0.1767 | 0.6691 | 1.4965 | 0.8980 | 0.5227 |
| mel_efficientnet_image_full_42 | 0.0381 | 0.0306 | 0.1339 | 0.2250 | 0.8979 | 0.9454 |
| mel_efficientnet_image_small_42 | 0.0836 | 0.1170 | 0.1100 | 0.2014 | 1.0000 | 0.9375 |
| pad_efficientnet_attention_full_42 | 0.1571 | 0.0745 | 0.3685 | 0.6578 | 0.9059 | 0.7468 |
| pad_efficientnet_attention_full_43 | 0.1740 | 0.0704 | 0.3583 | 0.6313 | 0.8735 | 0.7542 |
| pad_efficientnet_attention_full_44 | 0.0504 | 0.0447 | 0.3941 | 0.6790 | 0.8912 | 0.7426 |
| pad_efficientnet_clinical_full_42 | 0.0381 | 0.0464 | 0.3809 | 0.7113 | 0.8706 | 0.7804 |
| pad_efficientnet_clinical_full_43 | 0.0325 | 0.0376 | 0.3754 | 0.7007 | 0.9000 | 0.7647 |
| pad_efficientnet_clinical_full_44 | 0.0499 | 0.0526 | 0.3859 | 0.7089 | 0.8853 | 0.7674 |
| pad_efficientnet_concat_full_42 | 0.0488 | 0.0409 | 0.3420 | 0.6138 | 0.9059 | 0.7760 |
| pad_efficientnet_concat_full_43 | 0.0466 | 0.0465 | 0.3478 | 0.6180 | 0.8971 | 0.7803 |
| pad_efficientnet_concat_full_44 | 0.0519 | 0.0412 | 0.3440 | 0.6026 | 0.8912 | 0.7624 |
| pad_efficientnet_gate_full_42 | 0.1039 | 0.0355 | 0.3428 | 0.6299 | 0.9176 | 0.8013 |
| pad_efficientnet_gate_full_43 | 0.1106 | 0.0502 | 0.3713 | 0.6737 | 0.8882 | 0.7517 |
| pad_efficientnet_gate_full_44 | 0.0949 | 0.0638 | 0.3649 | 0.6460 | 0.9088 | 0.7702 |
| pad_efficientnet_image_full_42 | 0.1530 | 0.0443 | 0.5127 | 1.0084 | 0.8588 | 0.6781 |
| pad_efficientnet_image_full_43 | 0.0672 | 0.0620 | 0.5330 | 1.0063 | 0.8794 | 0.6187 |
| pad_efficientnet_image_full_44 | 0.1147 | 0.0789 | 0.5283 | 1.0213 | 0.8618 | 0.6451 |
| pad_efficientnet_image_small_42 | 0.1160 | 0.1159 | 0.6898 | 1.3212 | 0.9333 | 0.4286 |
| pad_efficientnet_missing_full_42 | 0.0713 | 0.0390 | 0.3562 | 0.6383 | 0.9029 | 0.7818 |
| pad_efficientnet_missing_full_43 | 0.0591 | 0.0684 | 0.3529 | 0.6327 | 0.9147 | 0.7781 |
| pad_efficientnet_missing_full_44 | 0.0504 | 0.0539 | 0.3501 | 0.6207 | 0.8912 | 0.7756 |
| pad_efficientnet_quality_full_42 | 0.0714 | 0.0391 | 0.3563 | 0.6383 | 0.9029 | 0.7818 |
| pad_efficientnet_quality_full_43 | 0.0591 | 0.0661 | 0.3529 | 0.6328 | 0.9147 | 0.7781 |
| pad_efficientnet_quality_full_44 | 0.0504 | 0.0540 | 0.3501 | 0.6207 | 0.8912 | 0.7756 |
| pad_resnet_image_small_42 | 0.0846 | 0.0760 | 0.6651 | 1.3122 | 0.9111 | 0.5366 |
| pad_vit_image_small_42 | 0.1406 | 0.0967 | 0.5892 | 1.1617 | 0.8889 | 0.5500 |
