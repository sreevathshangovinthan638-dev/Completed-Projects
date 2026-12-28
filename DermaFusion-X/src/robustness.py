import json

import numpy as np
import pandas as pd
import torch

from .image_quality import quality
from .model import encode
from .prediction import attribution
from .train import ROOT, cohort, restore
from .vision import backbone, read, transform


def robustness(run="pad_efficientnet_quality_full_42"):
    folder = ROOT / "models/checkpoints" / run
    cfg = json.loads((folder / "run.json").read_text())["config"]
    model, prep, state = restore(folder)
    d = cohort(cfg["dataset"], cfg["budget"])
    d = (
        d[d.split == "test"]
        .sample(frac=1, random_state=42)
        .head(32)
        .reset_index(drop=True)
    )
    labels = torch.tensor([state["names"].index(k) for k in d.standardized_diagnosis])
    rows = []
    net = backbone(cfg["arch"])
    c, _ = encode(d, prep)
    images = [read(p) for p in d.image_path]
    rng = np.random.default_rng(42)
    for mode in ["clean", "noise", "brightness", "contrast", "blur"]:
        x = torch.stack([transform(im, cfg["arch"], mode, rng) for im in images])
        raw = (
            (
                (
                    x * torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
                    + torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
                )
                * 255
            )
            .round()
            .clamp(0, 255)
            .byte()
        )
        q = torch.tensor(
            [
                [
                    quality(a.permute(1, 2, 0).numpy()[:, :, ::-1].copy())[
                        "image_quality_score"
                    ]
                ]
                for a in raw
            ],
            dtype=torch.float32,
        )
        if mode == "clean":
            q = torch.tensor(d.image_quality_score.to_numpy(), dtype=torch.float32)[
                :, None
            ]
        with torch.no_grad():
            emb = torch.cat([net(b) for b in x.split(8)])
            pred = model(emb, c, q).argmax(1)
            rows.append([mode, len(d), float((pred == labels).float().mean())])
        if mode == "clean":
            _, maps = attribution(net, cfg["arch"], model, x[:1], c[:1], q[:1])
            _, flip = attribution(
                net, cfg["arch"], model, x[:1].flip(3), c[:1], q[:1], int(pred[0])
            )
            import copy

            torch.manual_seed(42)
            random = copy.deepcopy(model)
            random.output.reset_parameters()
            _, null = attribution(
                net, cfg["arch"], random, x[:1], c[:1], q[:1], int(pred[0])
            )
            print("Attribution sanity check: mean absolute difference")
            for key, a in maps.items():
                print(
                    key,
                    "flip",
                    np.abs(a - flip[key][:, ::-1]).mean(),
                    "random head",
                    np.abs(a - null[key]).mean(),
                )
    table = pd.DataFrame(rows, columns=["mode", "n", "accuracy"])
    print(table)
    table.to_csv(ROOT / "results/comparisons/robustness.csv", index=False)


if __name__ == "__main__":
    robustness()
