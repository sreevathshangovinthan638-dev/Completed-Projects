"""Optional last-block experiment. Keep these weights separate from the frozen feature cache."""

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import f1_score

from .train import ROOT, cohort, encode, restore
from .vision import backbone, read, transform


def tune(run, epochs=1, limit=None):
    if epochs < 1 or (limit is not None and limit < 1):
        raise ValueError("Positive epochs and limit required")
    source = ROOT / "models/checkpoints" / run
    cfg = json.loads((source / "run.json").read_text())["config"]
    arch = cfg["arch"]
    if cfg["fusion"] != "image" or arch not in ("efficientnet", "resnet"):
        raise ValueError("Choose a CNN image-only checkpoint")
    torch.manual_seed(cfg["seed"])
    head, prep, state = restore(source)
    net = backbone(arch)
    block = net.features[-1] if arch == "efficientnet" else net.layer4[-1]
    block.requires_grad_(True)
    opt = torch.optim.AdamW(
        [
            {"params": block.parameters(), "lr": 1e-5},
            {"params": head.parameters(), "lr": 1e-4},
        ]
    )
    dest = source / ("tune_" + str(limit or "full"))
    dest.mkdir(exist_ok=True)
    d = cohort(cfg["dataset"], cfg["budget"])
    rng = np.random.default_rng(cfg["seed"])
    labels = torch.tensor([state["names"].index(k) for k in d.standardized_diagnosis])
    c, _ = encode(d, prep)
    q = torch.ones(len(d), 1)
    last = dest / "last.pt"
    start = 0
    best = -1
    if last.exists():
        obj = torch.load(last, weights_only=True)
        block.load_state_dict(obj["block"])
        head.load_state_dict(obj["head"])
        opt.load_state_dict(obj["opt"])
        best = obj["best"]
        start = obj["epoch"]
        torch.set_rng_state(obj["torch"])
        rng.bit_generator.state = obj["rng"]
    for epoch in range(start, epochs):
        for part in ["train", "validation"]:
            training = part == "train"
            head.train(training)
            # Keep batch-normalization statistics frozen for small batches.
            net.eval()
            ids = d[d.split == part].index.to_numpy(copy=True)
            if training:
                rng.shuffle(ids)
            ids = ids[:limit]
            preds = []
            for k in range(0, len(ids), 4):
                subset = ids[k : k + 4]
                x = torch.stack(
                    [
                        transform(
                            read(d.image_path[i]),
                            arch,
                            "aug" if training else "clean",
                            rng,
                        )
                        for i in subset
                    ]
                )
                with torch.set_grad_enabled(training):
                    z = head(net(x), c[subset], q[subset])
                    loss = torch.nn.functional.cross_entropy(z, labels[subset])
                    if training:
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    preds.extend(z.argmax(1).tolist())
            print(run, epoch + 1, part, len(ids), flush=True)
        score = float(f1_score(labels[ids], preds, average="macro", zero_division=0))
        save = dict(
            head=head.state_dict(),
            block=block.state_dict(),
            opt=opt.state_dict(),
            epoch=epoch + 1,
            best=max(score, best),
            rng=rng.bit_generator.state,
            torch=torch.get_rng_state(),
        )
        if score > best:
            best = score
            torch.save(save, dest / "best.pt")
        torch.save(save, last)
        torch.load(last, weights_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    tune(**vars(parser.parse_args()))
