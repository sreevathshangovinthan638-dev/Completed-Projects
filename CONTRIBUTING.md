# Contributing to DermaFusion-X

Open an issue describing the reproducibility problem or proposed analysis. Include the commit, Python version and a minimal data-free example. Please keep patient images, record identifiers, private paths, secrets and notebook outputs out of issues and commits.

From DermaFusion-X, use Python 3.11 and run the public checks.

```sh
python -m pip install numpy==2.2.6 nbformat==5.10.4 PyYAML==6.0.2
python -m unittest discover -s tests -p test_reliability.py -v
python tests/check_release.py
```

Use a branch and pull request. Explain changes to the cohort, grouping unit, seed, preprocessing, model selection or calibration. Separate exploratory analyses from fixed comparisons. Report failed checks and attach aggregate results only. Read the [data card](DermaFusion-X/DATA_CARD.md) before any local study. Submit only material you may contribute under Apache-2.0.
