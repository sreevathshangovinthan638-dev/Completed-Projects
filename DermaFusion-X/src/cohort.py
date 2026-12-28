import pandas as pd

from .dataset import MASTER, SOURCES, validate


def cohort(dataset, budget):
    data = validate(pd.read_csv(MASTER, low_memory=False))
    if dataset in ("combined", "external", "padbinary", "isicbinary"):
        # Same diagnoses only. Do not mix the unverified binary folder taxonomy.
        d = data[data.standardized_diagnosis.isin(["BCC", "SCC", "MEL", "NEV"])].copy()
        d = d[d.dataset_source.isin([SOURCES["pad"], SOURCES["isic"]])]
        if dataset in ("external", "padbinary"):
            d = d[d.dataset_source == SOURCES["pad"]]
        elif dataset == "isicbinary":
            d = d[d.dataset_source == SOURCES["isic"]]
        d["standardized_diagnosis"] = d.malignancy_label.map(
            {0: "benign", 1: "malignant"}
        )
    else:
        d = data[data.dataset_source == SOURCES[dataset]].copy()
    if budget != "full":
        sizes = {"smoke": (2, 1, 1), "small": (30, 8, 8)}[budget]
        d = pd.concat(
            [
                g.sample(min(n, len(g)), random_state=42)
                for split, n in zip(["train", "validation", "test"], sizes)
                for _, g in d[d.split == split].groupby("standardized_diagnosis")
            ]
        )
    return d.reset_index(drop=True)
