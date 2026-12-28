# Run the project

Use Python 3.11. Create a virtual environment and select it as the VS Code Jupyter kernel. Install the pinned dependencies with python -m pip install -r requirements.txt. JupyterLab is optional. Run commands from DermaFusion-X. The first encoder call downloads weights from PyTorch or Hugging Face.

## Private inputs

```text
datasets/PAD_UFES_20/metadata.csv
datasets/PAD_UFES_20/imgs_part_*/
datasets/ISIC_9_Classes/<collection>/{Train,Test}/<class>/
datasets/Melanoma_10000/<collection>/{train,test}/<class>/
models/{train,validation,test}_split.csv
```

Obtain the authorized originals listed in [the dataset report](DATASET_REPORT.md). The local split CSVs must contain the matching PAD metadata with image IDs and patient groups. The earlier documented notebook describes the baseline split creation. Recreating these splits can change results. Historical transfer also requires the compatible best_vit_model.keras and best_mlp_model.keras. Only load trusted local checkpoint and joblib files.

## Commands

```bash
python DermaFusionX_Master.py --help
python DermaFusionX_Master.py --mode audit
python DermaFusionX_Master.py --mode metadata
python DermaFusionX_Master.py --mode datasets --refresh
python DermaFusionX_Master.py --mode train --smoke --augment
python DermaFusionX_Master.py --mode evaluate --smoke --augment
python DermaFusionX_Master.py --mode compare --resume
python -m src.extended
python -m src.diagnostics
python -m src.quality_check
python -m src.summary
python DermaFusionX_Master.py --mode robustness
python DermaFusionX_Master.py --mode explain --budget full
python DermaFusionX_Master.py --mode report --budget full
python DermaFusionX_Master.py --mode verify
python -m unittest discover -s tests -v
```

Use metadata to download tables and datasets --refresh to rebuild hashes and the private CSV. Preprocess is an alias for the dataset stage. Without --refresh it reuses the inventory and split manifests. Do not reuse them after changing images. The all mode chains audit, conditional download, preparation, one configured training run, evaluation and an example report. Use compare for the 29-run matrix. The extended module covers the additional full-size comparisons. A complete run needs significant CPU time.

Settings live in configs/default.yaml. Use --dataset pad, isic, mel, combined or external. Pick --arch efficientnet, resnet or vit and --fusion image, clinical, concat, attention, gate, missing or quality. Use image for mel. Budget small samples up to 30 training and eight validation and test examples per label. Full uses all eligible rows. Smoke uses up to two training examples and one per held-out split per label. Set --epochs, --batch-size, --lr and --seed consistently for all stages. Device applies to the image encoder. Heads run on CPU. No GPU run was verified.

For a one-batch tuning check run python -m src.finetune pad_resnet_image_small_42 --limit 4. Omitting the limit uses the configured cohort. Tuning keeps a separate last block and head under the run folder. The main dashboard uses the frozen-encoder experiments only.

## Notebook

Open [the master notebook](../notebooks/DermaFusionX_Master.ipynb). Leave DOWNLOAD, REBUILD, TRAIN, COMPARE, EXTENDED and DEMO false to review existing local outputs. Enable only the steps you intend to run. The widget accepts a local image path, optional matching values and a model. Blank image input selects a validation example. PDFs contain images. Never post them or notebook outputs publicly.

Use --resume with identical settings for interrupted training. A saved run is reused on success. Evaluation returns the cached metrics when present. To change settings with the same run ID, archive the checkpoint and corresponding metrics directory together. Keep backups of previous results.

## Reliability extension

See the [patient-wise study](RELIABILITY.md) for six-fold evaluation, split conformal sets, paired statistics and explanation sanity checks. The additional conformal fit is separate from dashboard inference. Grad-CAM++ showed weak sensitivity to classifier randomization.
