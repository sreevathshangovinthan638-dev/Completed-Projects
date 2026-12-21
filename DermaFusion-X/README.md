# DermaFusion-X: Explainable Multimodal Skin Cancer Detection

A Jupyter research project combining a Vision Transformer with a clinical MLP. Cross-attention uses a clinical embedding to weight 196 image patches. The image transfer pipeline moves from nine ISIC classes to binary classification and then six PAD-UFES-20 classes.

**Status** — Single-batch checks and model serialization passed. Full training and held-out evaluation of the new pipeline remain pending. This is research software. The ISIC test partition has no seborrheic keratosis examples after conflict removal.

## Explore the project

- [Documented PAD lessons](notebooks/01_PAD_Documented.ipynb) cover preprocessing and baseline training.
- [Transfer and fusion notebook](notebooks/02_DermaFusion_X.ipynb) runs the audit, training, evaluation and attention visualization.
- [Python implementation](src/dermafusion.py) defines the data checks and model components.
- [Methodology and limitations](reports/Methodology.md) explains the splits and duplicate exclusions.

## Local setup

Use Python 3.11 in a virtual environment. From this directory run the following commands.

```sh
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

Supply authorized local copies of the data and baseline artifacts. The expected layout is shown below. Each external class folder contains images.

```text
datasets/
  PAD_UFES_20/metadata.csv
  PAD_UFES_20/imgs_part_*/
  ISIC_9_Classes/<collection>/{Train,Test}/<class>/
  Melanoma_10000/<collection>/{train,test}/<class>/
models/
  best_vit_model.keras
  best_mlp_model.keras
  train_split.csv
  validation_split.csv
  test_split.csv
```

The documented lessons write baseline files under `results/lesson_run/models/`. If generating baselines locally, copy the five matching files into `models/`. Use checkpoints and splits from the same run.

Open notebook 02 with `RUN = False` to check the dataset and paired inputs. The initial audit hashes the images. Use `audit(refresh=True)` after replacing files. To train, restart the kernel, set `RUN = True` and run in order.

Keep clinical records, images, checkpoints, generated reports and predictions local. Clear notebook outputs before committing changes because outputs can contain patient identifiers or images.
