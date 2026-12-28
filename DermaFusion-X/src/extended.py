"""Larger CPU runs, separate from the balanced pilots."""

import pandas as pd

from .evaluate import evaluate
from .experiments import ROOT, train, yaml


def extended():
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    (ROOT / "results/comparisons").mkdir(exist_ok=True, parents=True)
    rows = []
    for dataset, mode in [
        ("isic", "image"),
        ("isic", "quality"),
        ("external", "image"),
        ("combined", "image"),
        ("mel", "image"),
    ]:
        run = dict(cfg, budget="full", dataset=dataset, fusion=mode)
        train(run, True)
        rows.append(evaluate(run))
        pd.DataFrame(rows).to_csv(
            ROOT / "results/comparisons/extended.csv", index=False
        )


if __name__ == "__main__":
    extended()
