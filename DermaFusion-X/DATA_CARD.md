# Data card

The [inventory and provenance report](docs/DATASET_REPORT.md) documents source terms, exclusions and splits. The [schema](docs/DATA_DICTIONARY.md) defines every manifest field.

Only aggregate results and software are distributed. To reproduce the clinical checks, obtain authorized PAD records, the matching patient split files and the source images. Keep all clinical fields, content hashes, images and reports local. The code license grants no rights over these data.

The PAD study uses smartphone images. The ISIC collection has eight usable diagnoses after audit. The binary collection has no verified patient identifiers. Clinical matching uses exact image IDs where possible. Repeated images and related records can remain undetected. These retrospective sources cannot establish clinical safety or represent an entire population.

The reliability study uses PAD only. Grouping relies on recorded patient identifiers. Do not apply the resulting cutoff to different checkpoints, cohorts or imaging domains.
