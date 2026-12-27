# Audit of S49

The local project contains the original analysis notebook, documented lessons, two original PAD model families, split files, predicted labels, histories, baseline charts, transfer code and previous audit tables. A separate backup preserved models, reports, source and notebooks before the new master study. Original image folders and the recovery directory were retained. Only datasets/ is counted, to avoid top-level collection copies.

Python 3.11.0 · Windows · Core i7-1165G7, four physical cores · 16.89 GB installed RAM · approximately 471 GB free on D at inspection · CPU PyTorch, CUDA unavailable. The virtual environment passed pip check. Added timm and PDF support. Installed package versions were compared with requirements.txt. Original TensorFlow 2.22 and Keras 3.16 remain available.

The legacy PAD metrics file reports 28.32% ViT and 73.12% clinical accuracy on a different cohort. These are historical records. The legacy nine-class pilot completed an 18-image training check and reloaded its checkpoint, with a Keras build warning. Do not use that pilot as a diagnostic benchmark. Master data checks identified 102 reference disagreements and loss of the ninth ISIC class. See [data audit](docs/DATASET_REPORT.md).

The original Git checkout was clean on codex/dermafusion tracking origin/main at 53750b7. The authenticated API confirmed private visibility, push access and no detected project license. There was one existing commit with seven files. No local research PDFs were found in research_papers. The [research guide](MASTER_PROJECT.md) links the sources consulted. Original training notebooks were retained without replaying long legacy training cells. Only the master notebook underwent full default cell execution in this round.
