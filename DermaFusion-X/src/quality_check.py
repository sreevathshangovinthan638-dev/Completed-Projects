"""One fixed preprocessing intervention. No tuning against test outcomes."""

import json

import cv2
import numpy as np
import pandas as pd
import torch

from .train import ROOT, cohort, restore, tensors
from .vision import backbone, read, transform


def corrected(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(
        lab[:, :, 0]
    )
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


@torch.no_grad()
def check():
    folder = ROOT / "models/checkpoints/pad_efficientnet_quality_full_43"
    model, prep, state = restore(folder)
    cfg = json.loads((folder / "run.json").read_text())["config"]
    d = cohort("pad", "full")
    d = d[d.split == "test"].reset_index(drop=True)
    (x, c, q), _ = tensors(d, cfg, prep)
    original = model(x, c, q).argmax(1)
    labels = torch.tensor([state["names"].index(k) for k in d.standardized_diagnosis])
    ids = np.where(d.quality != "Acceptable")[0]
    net = backbone(cfg["arch"])
    for k in range(0, len(ids), 8):
        sub = ids[k : k + 8]
        batch = torch.stack(
            [transform(corrected(read(d.image_path[i])), cfg["arch"]) for i in sub]
        )
        x[sub] = net(batch)
    changed = model(x, c, q).argmax(1)
    rows = []
    for name, scope in [("whole", np.arange(len(d))), ("flagged", ids)]:
        rows.append(
            dict(
                scope=name,
                n=len(scope),
                baseline=float((original[scope] == labels[scope]).float().mean()),
                clahe=float((changed[scope] == labels[scope]).float().mean()),
                changes=int((original[scope] != changed[scope]).sum()),
            )
        )
    out = pd.DataFrame(rows)
    print(out)
    out.to_csv(ROOT / "results/comparisons/quality_preprocessing.csv", index=False)


if __name__ == "__main__":
    check()
