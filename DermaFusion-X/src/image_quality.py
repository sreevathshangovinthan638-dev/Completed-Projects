import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dataset_analysis"
SOURCES = {"pad": "PAD_UFES_20", "isic": "ISIC_9_Classes", "mel": "Melanoma_10000"}


def quality(im):
    h, w = im.shape[:2]
    gray = cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (224, 224), interpolation=cv2.INTER_AREA
    )
    freq = cv2.dct(cv2.resize(gray, (32, 32)).astype("float32"))[:8, :8].flatten()[1:]
    phash = "p" + np.packbits(freq > np.median(freq)).tobytes().hex()
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    dark, light = (gray < 6).mean(), (gray > 249).mean()
    brightness, contrast = gray.mean(), gray.std()
    warnings = [
        k
        for k, v in {
            "blur": blur < 40,
            "dark": dark > 0.1,
            "bright": light > 0.1,
            "low contrast": contrast < 18,
            "small": min(w, h) < 224,
            "border": (gray[:8] < 6).mean() > 0.3,
        }.items()
        if v
    ]
    score = max(0, 1 - len(warnings) * 0.25)
    return dict(
        width=w,
        height=h,
        phash=phash,
        blur=blur,
        brightness=brightness,
        contrast=contrast,
        dark=dark,
        light=light,
        warnings="|".join(warnings),
        image_quality_score=score,
        quality="Acceptable"
        if not warnings
        else "Moderate"
        if len(warnings) == 1
        else "Poor",
    )


def inspect(p):
    raw = p.read_bytes()
    row = dict(
        image_path=p.relative_to(ROOT).as_posix(),
        image_id=p.stem,
        dataset_source=p.relative_to(ROOT).parts[1],
        format=p.suffix.lower(),
        duplicate_group=hashlib.sha256(raw).hexdigest(),
    )
    try:
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        row.update(quality(im))
    except (cv2.error, AttributeError, ValueError):
        row["quality"] = "Corrupt"
    return row


def scan():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    paths = sorted(
        p
        for name in SOURCES.values()
        for p in (ROOT / "datasets" / name).rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )
    with ThreadPoolExecutor(4) as pool:
        d = pd.DataFrame(pool.map(inspect, paths))
    print(d.groupby(["dataset_source", "quality"]).size())
    d.to_csv(OUT / "inventory.csv", index=False)


if __name__ == "__main__":
    scan()
