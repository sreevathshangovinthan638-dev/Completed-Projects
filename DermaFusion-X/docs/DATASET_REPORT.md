# Dataset report

Use the [PAD release](https://data.mendeley.com/datasets/zr7vgbcyr2/1), [ISIC challenge files](https://challenge.isic-archive.com/data/) and [HAM collection 212](https://api.isic-archive.com/collections/212/) under their respective terms. The exact provenance of the local binary folders remains unresolved.

| Collection | Files | Extra byte copies | Excluded | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|
| PAD PNG | 2298 | 15 | 170 | 1441 | 347 | 340 |
| ISIC JPEG | 2357 | 157 | 540 | 1453 | 275 | 89 |
| Binary JPEG | 10605 | 22 | 145 | 8033 | 1428 | 999 |

All 15,260 files decoded with OpenCV. There were 15,066 unique SHA-256 values and 194 extra copies. The 388 rows with a repeated digest include originals. The 117 perceptual hashes shared across collections involved 251 files. Equality is a candidate match. Hashing cannot establish identity or catch every crop. Exclusion reasons overlap. The final 14,405 rows have no observed overlap of recorded patient, lesion, image ID or hash across partitions. Unknown patients can still repeat.

PAD supplied 2,298 matched records. Age, site or other modeled features were available for 1,838 of the 1,860 ISIC rows matched by exact ID to the 2019 training table. The remaining 497 ISIC rows lacked that match. The 2020 tables (33,126 training and 10,982 test rows) had no matching local identifiers. Metadata was obtained directly from the challenge archive without using Kaggle credentials. The downloader validates CSV structure and unique IDs and records SHA-256 digests for the challenge tables. Independent provider checksums were not available for every file. The binary names could not be linked to patient records. No approximate clinical joins were made. The expanded HAM archive contains 11,720 entries and overlaps 1,512 local rows, all already covered by 2019. Harvard Dataverse returned HTTP 403 for the original release. Use the expanded archive only as a distinct source.

The original pipeline removed 310 ISIC conflicting rows and two other copies. The 2019 ground truth check found 102 mismatches, including rows already excluded. The eligible ISIC data have zero SEK examples. PAD retains its saved patient split with additional conservative exclusions. For repeated lesion numbers or perceptual hashes the more protected partition takes precedence. Patient identification is unavailable in both external image collections. PAD lesion numbers can recur across patients, so this conservative rule can exclude distinct photographs.

Images range from 147 to 3474 pixels wide in PAD and 576 to 6688 in ISIC. The binary images are 300 pixels square. Quality counts were 7,535 acceptable, 5,040 moderate and 2,685 poor. Blur variance below 40, contrast below 18, more than 10% extreme pixels at either end, dark upper border or a side below 224 pixels trigger warnings. These engineering thresholds were inspected descriptively. No expert quality labels were available.

See [field definitions](DATA_DICTIONARY.md). Local counts and plots are under results/dataset_analysis and results/visualizations.
