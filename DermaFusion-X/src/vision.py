import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(3)
cv2.setNumThreads(1)


def backbone(arch, device="cpu"):
    if arch == "efficientnet":
        m = models.efficientnet_b0(weights="DEFAULT")
        m.classifier = nn.Identity()
    elif arch == "resnet":
        m = models.resnet50(weights="IMAGENET1K_V1")
        m.fc = nn.Identity()
    else:
        import timm

        m = timm.create_model(
            "vit_tiny_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0
        )
    return m.to(device).eval().requires_grad_(False)


def read(path):
    im = cv2.imread(str(ROOT / path))
    if im is None:
        raise ValueError("Unreadable image")
    return im


def transform(im, arch, mode="clean", rng=None):
    im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
    if mode == "aug":
        im = cv2.warpAffine(
            im,
            cv2.getRotationMatrix2D((112, 112), rng.uniform(-12, 12), 1),
            (224, 224),
            borderMode=cv2.BORDER_REFLECT,
        )
        if rng.random() < 0.5:
            im = cv2.flip(im, int(rng.integers(-1, 2)))
        im = np.clip(im * rng.uniform(0.9, 1.1) + rng.uniform(-12, 12), 0, 255)
    if mode == "blur":
        im = cv2.GaussianBlur(im, (11, 11), 3)
    if mode == "noise":
        im = np.clip(im + rng.normal(0, 12, im.shape), 0, 255)
    if mode == "brightness":
        im = np.minimum(im.astype(float) + 24, 255)
    if mode == "contrast":
        im = (im.astype(float) - 128) * 0.7 + 128
    x = torch.tensor(im[:, :, ::-1].copy(), dtype=torch.float32).permute(2, 0, 1) / 255
    if arch == "vit":
        return (x - 0.5) / 0.5
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]


def features(d, arch, bs=16, device="cpu", mode="clean", seed=42):
    folder = (
        ROOT
        / "results/features"
        / arch
        / (mode if mode == "clean" else mode + str(seed))
    )
    folder.mkdir(exist_ok=True, parents=True)
    files = [folder / (h + ".bin") for h in d.duplicate_group]
    packed = folder / (
        hashlib.sha256("".join(d.duplicate_group).encode()).hexdigest() + ".npy"
    )
    if packed.exists():
        return torch.from_numpy(np.load(packed))
    pending = [i for i, p in enumerate(files) if not p.exists()]
    if pending:
        net = backbone(arch, device)
        paths = d.image_path.tolist()
        with torch.no_grad():
            for k in range(0, len(pending), bs):
                ids = pending[k : k + bs]
                batch = torch.stack(
                    [
                        transform(
                            read(paths[i]),
                            arch,
                            mode,
                            np.random.default_rng(seed + int(files[i].stem[:8], 16)),
                        )
                        for i in ids
                    ]
                )
                for i, arr in zip(ids, net(batch.to(device)).cpu().numpy()):
                    from uuid import uuid4

                    tmp = files[i].with_suffix("." + uuid4().hex + ".tmp")
                    tmp.write_bytes(arr.astype("float32").tobytes())
                    tmp.replace(files[i])
                if k % (bs * 10) == 0:
                    print(arch, mode, k, len(pending), flush=True)
    arr = np.stack([np.fromfile(p, dtype="float32") for p in files])
    import os

    tmp = packed.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as writer:
        np.save(writer, arr)
    tmp.replace(packed)
    return torch.from_numpy(arr)


if __name__ == "__main__":
    import pandas as pd

    d = pd.read_csv(ROOT / "reports/pad_manifest.csv").rename(
        columns={"path": "image_path", "digest": "duplicate_group"}
    )
    features(d[d.eligible], "efficientnet")
