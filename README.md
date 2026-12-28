# Completed Projects

## [DermaFusion-X · S49](DermaFusion-X/README.md)

**Explainable Multimodal Deep Learning System for Early Skin Cancer Detection and Malignancy Risk Prediction**

[Master notebook](DermaFusion-X/notebooks/DermaFusionX_Master.ipynb) · [Python entry point](DermaFusion-X/DermaFusionX_Master.py) · [Research guide](DermaFusion-X/MASTER_PROJECT.md) · [Status](DermaFusion-X/PROJECT_STATUS.md) · [Experimental findings](DermaFusion-X/docs/EXPERIMENT_RESULTS.md)

The project compares image, clinical and multimodal models. The quality-aware gate averaged 75.69% accuracy and 0.6935 macro F1 across three seeds on 340 held-out PAD images. The results have important class-specific limitations. The repository contains research code and documentation only. No clinical validation has been established.

### Research validation

[Patient-wise evaluation](DermaFusion-X/docs/RELIABILITY.md) · [Data card](DermaFusion-X/DATA_CARD.md) · [Model card](DermaFusion-X/docs/MODEL_CARD.md) · [Citation](CITATION.cff) · [Changes](CHANGELOG.md)

The conformal prediction sets included every recorded diagnosis for 200 of 206 test patients. Sets averaged 2.13 labels per image. The explanation audit found weak sensitivity to classifier randomization for Grad-CAM++.

[Contribute](CONTRIBUTING.md) · [Report a security concern](SECURITY.md)

## License

[Apache-2.0](LICENSE) applies to the original DermaFusion-X code. External datasets, images, publications, dependencies and weights retain their own terms.
