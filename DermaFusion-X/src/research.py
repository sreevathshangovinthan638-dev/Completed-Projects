"""Local PAD research checks. No training or downloads at import time."""

import copy
import hashlib
import json
import time

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .dataset import MASTER
from .model import Head, encode
from .prediction import attribution
from .reliability import (
    coverage,
    overlap,
    paired_accuracy,
    patient_cutoff,
    prediction_sets,
)
from .train import ROOT, cohort, restore, take
from .vision import backbone, features, read, transform


def fixed_fit(d, x, q, y, tr, seed=42):
    """Fit the clinical transforms and a fixed-budget gate on just the fitting patients."""
    torch.manual_seed(seed)
    fit = d.copy()
    fit["split"] = "held_out"
    fit.loc[tr, "split"] = "train"
    c, _ = encode(fit)
    counts = torch.bincount(y[tr], minlength=6)
    if torch.any(counts == 0):
        raise ValueError("A fitting partition lost a diagnosis")
    net = Head(x.shape[1], c.shape[1], 6, "quality")
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    loss = torch.nn.CrossEntropyLoss(weight=(counts.float().mean() / counts).sqrt())
    for _ in range(8):
        for idx in torch.tensor(tr.copy())[torch.randperm(len(tr))].split(16):
            opt.zero_grad()
            cost = loss(net(x[idx], c[idx], q[idx]), y[idx])
            if not torch.isfinite(cost):
                raise ValueError("Nonfinite training loss")
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(x, c, q).softmax(1).numpy()


def stability(d, model, c, q, indices):
    """Hold the target fixed and compare flip consistency with a randomized readout."""
    torch.manual_seed(42)
    net = backbone("efficientnet")
    randomized = copy.deepcopy(model)
    randomized.output.reset_parameters()
    rows = []
    for i in indices:
        x = transform(read(d.image_path[i]), "efficientnet")[None]
        args = (c[i : i + 1], q[i : i + 1])
        with torch.no_grad():
            target = int(model(net(x), *args).argmax())

        def maps(m, im):
            return attribution(net, "efficientnet", m, im, *args, cls=target)[1]

        original = maps(model, x)
        flipped = maps(model, x.flip(3))
        null = maps(randomized, x)
        for key, a in original.items():
            rows.append((key, overlap(a, flipped[key][:, ::-1]), overlap(a, null[key])))
    frame = pd.DataFrame(rows, columns=["method", "flip", "random_head"])
    result = {}
    for method, g in frame.groupby("method"):
        valid = g.dropna()
        result[method] = dict(
            n=len(g),
            valid=len(valid),
            excluded=len(g) - len(valid),
            flip_iou=float(valid.flip.median()) if len(valid) else None,
            random_iou=float(valid.random_head.median()) if len(valid) else None,
        )
    return result


def run():
    started = time.monotonic()
    d = cohort("pad", "full")
    names = sorted(d.standardized_diagnosis.unique())
    if len(names) != 6 or d.patient_id.isna().any():
        raise ValueError("Requires complete PAD grouping")
    digest = hashlib.sha256(MASTER.read_bytes()).hexdigest()
    patients = d.patient_id.to_numpy()
    x = features(d, "efficientnet")
    q = torch.tensor(d.image_quality_score.to_numpy(), dtype=torch.float32)[:, None]
    labels = np.array([names.index(k) for k in d.standardized_diagnosis])
    y = torch.tensor(labels.copy())
    test = np.where(d.split == "test")[0]
    train = np.where(d.split == "train")[0]
    dev = np.where(d.split != "test")[0]

    def disjoint(a, b):
        if set(patients[a]) & set(patients[b]):
            raise ValueError("Patient overlap")

    disjoint(dev, test)
    # Reserve calibration patients from the training partition. Do not select a checkpoint on them.
    fit, cal = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            train, groups=patients[train]
        )
    )
    fit, cal = train[fit], train[cal]
    disjoint(fit, cal)
    p = fixed_fit(d, x, q, y, fit)
    cutoff = patient_cutoff(p[cal], labels[cal], patients[cal])
    sets = prediction_sets(p[test], cutoff)
    result = dict(
        manifest=digest,
        classes=names,
        conformal=dict(
            alpha=0.1,
            fit_images=len(fit),
            calibration_patients=len(set(patients[cal])),
            cutoff=cutoff,
            **coverage(sets, labels[test], patients[test]),
        ),
    )
    print(result["conformal"], flush=True)
    predictions = {}
    for mode in ["image", "quality"]:
        folder = ROOT / "models/checkpoints" / f"pad_efficientnet_{mode}_full_42"
        info = json.loads((folder / "run.json").read_text())
        model, prep, state = restore(folder)
        if (
            info["version"] != digest
            or state["names"] != names
            or info["status"] != "trained"
        ):
            raise ValueError("Incompatible checkpoint")
        c, _ = encode(d, prep)
        with torch.no_grad():
            predictions[mode] = model(*take((x, c, q), test)).argmax(1).numpy()
    result["paired"] = paired_accuracy(
        labels[test], predictions["quality"], predictions["image"], patients[test]
    )
    folds = []
    split = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
    for i, (a, b) in enumerate(split.split(dev, labels[dev], patients[dev])):
        tr, va = dev[a], dev[b]
        disjoint(tr, va)
        prob = fixed_fit(d, x, q, y, tr)
        pred = prob[va].argmax(1)
        gold = labels[va]
        supported = np.unique(gold)
        aucs = [roc_auc_score(gold == k, prob[va, k]) for k in supported]
        row = dict(
            fold=i + 1,
            images=len(va),
            patients=len(set(patients[va])),
            classes=len(supported),
            accuracy=float((pred == gold).mean()),
            balanced=float(balanced_accuracy_score(gold, pred)),
            macro_f1=float(
                f1_score(gold, pred, labels=range(6), average="macro", zero_division=0)
            ),
            auroc=float(np.mean(aucs)),
        )
        print(row, flush=True)
        folds.append(row)
    result["folds"] = folds
    # One reproducible test image per sampled patient. No correctness filtering.
    idx = (
        d.iloc[test]
        .sample(frac=1, random_state=42)
        .drop_duplicates("patient_id")
        .index[:32]
    )
    result["stability"] = stability(d, model, c, q, idx)
    result.update(
        seconds=time.monotonic() - started,
        rss_end_mb=psutil.Process().memory_info().rss / 1e6,
    )
    path = ROOT / "results/comparisons/reliability.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    print(run())
