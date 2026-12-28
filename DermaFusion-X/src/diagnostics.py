"""Post-training checks on held-out PAD and two unrelated example photographs."""

import json
import shutil

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_sample_images

from .evaluate import masks
from .train import ROOT, cohort, restore, tensors
from .vision import backbone, transform

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def finalize():
    table = pd.read_csv(ROOT / "results/comparisons/runs.csv")
    full = table[table.budget == "full"]
    assert len(full) == 21
    best = full.groupby("fusion").val_macro_f1.mean().idxmax()
    selected = (
        full[full.fusion == best].sort_values("val_macro_f1", ascending=False).iloc[0]
    )
    folder = ROOT / "models/checkpoints" / selected.run
    dest = ROOT / "models/final_models" / selected.run
    dest.mkdir(exist_ok=True, parents=True)
    for f in ["best.pt", "prep.joblib", "run.json"]:
        shutil.copy2(folder / f, dest / f)
    target = ROOT / "results/metrics" / selected.run
    shutil.copy2(target / "metrics.json", dest / "metrics.json")
    model, prep, state = restore(dest)
    info = json.loads((dest / "run.json").read_text())
    cfg = info["config"]
    d = cohort("pad", "full")
    arr, _ = tensors(d, cfg, prep)
    test = d[d.split == "test"].copy()
    with torch.no_grad():
        y = model(*(a[test.index.to_list()] for a in arr)).argmax(1)
        test["hit"] = [
            state["names"][i] == j for i, j in zip(y, test.standardized_diagnosis)
        ]
        groups = test.groupby("patient_id").hit.agg(["sum", "count"]).to_numpy()
        draws = np.random.default_rng(42).choice(
            len(groups), (2000, len(groups)), replace=True
        )
        totals = groups[draws].sum(1)
        ci = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
        print(selected.run, len(groups), "patient bootstrap accuracy interval", ci)
        net = backbone(cfg["arch"])
        other = load_sample_images().images
        emb = net(
            torch.stack([transform(im[:, :, ::-1].copy(), cfg["arch"]) for im in other])
        )
        c = masks(tuple(a[:2] for a in arr))[1]
        z = model(emb, c, torch.ones(2, 1))
        center = arr[0][d[d.split == "train"].index.to_list()].mean(0)
        scores = np.column_stack(
            [
                (1 - z.softmax(1).max(1).values).numpy(),
                -z.logsumexp(1).numpy(),
                (emb - center).norm(dim=1).numpy(),
            ]
        )
        limits = json.loads((dest / "metrics.json").read_text())["ood_limits"]
        print("Unrelated photo flags", (scores > limits).any(1))
    groups = pd.read_csv(target / "subgroups.csv")
    groups = groups.dropna(subset=["accuracy"])
    groups.index = (
        groups.field + " " + groups.group + " (n=" + groups.n.astype(str) + ")"
    )
    groups.accuracy.plot.barh(
        figsize=(9, 7),
        color="teal",
        xlim=(0, 1),
        title="Descriptive subgroup accuracy | " + selected.run,
    )
    plt.tight_layout()
    plt.savefig(ROOT / "results/visualizations/subgroups.png")
    plt.close()
    print("Total measured train jobs seconds", table.seconds.sum())


if __name__ == "__main__":
    finalize()
