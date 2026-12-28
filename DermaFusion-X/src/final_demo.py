"""Offline demonstration. Requires trusted local weights and preprocessing files."""

from pathlib import Path
import hashlib
import json
import io
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models
from .dataset import ROOT, MASTER, FIELDS, NUM
from .train import restore, cohort
from .prediction import infer_loaded, report

PAD = "pad_efficientnet_quality_full_43"
BINARY = "combined_efficientnet_image_full_42"
ISIC = "isic_efficientnet_image_full_42"
CHOICES = {
    "PAD / six diagnoses + optional clinical fields": PAD,
    "ISIC / eight diagnoses": ISIC,
    "Binary / BCC, SCC or MEL vs NEV only": BINARY,
}
CACHE = ROOT / "models/demo_assets"
RESULTS = ROOT / "results"


class Rejected(ValueError):
    """Input that must not reach the model."""


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encoder_path():
    return (
        Path(torch.hub.get_dir()) / "checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
    )


def paths(run):
    if run not in CHOICES.values():
        raise ValueError("Select a supported demo checkpoint")
    folder = ROOT / "models/checkpoints" / run
    return [
        folder / "best.pt",
        folder / "prep.joblib",
        folder / "run.json",
        RESULTS / "metrics" / run / "metrics.json",
        encoder_path(),
    ]


def prepare():
    """Once per local installation. Compute only a training centroid from cached features."""
    CACHE.mkdir(parents=True, exist_ok=True)
    version = digest(MASTER)
    for run in CHOICES.values():
        sources = paths(run)
        info = json.loads(sources[2].read_text())
        cfg = info["config"]
        if (
            info["version"] != version
            or info["status"] != "trained"
            or cfg["arch"] != "efficientnet"
        ):
            raise ValueError("Checkpoint or dataset mismatch")
        hashes = [digest(p) for p in sources]
        if not hashes[-1].startswith("7f5810bc"):
            raise ValueError("Unexpected encoder weights")
        d = cohort(cfg["dataset"], cfg["budget"])
        cache = RESULTS / "features/efficientnet/clean"
        packed = cache / (
            hashlib.sha256("".join(d.duplicate_group).encode()).hexdigest() + ".npy"
        )
        idx = d.index[d.split == "train"].tolist()
        if packed.exists():
            f = np.load(packed, allow_pickle=False)[idx]
        else:
            f = np.stack(
                [
                    np.fromfile(cache / (h + ".bin"), dtype="float32")
                    for h in d.iloc[idx].duplicate_group
                ]
            )
        if f.shape != (info["train"], 1280) or not np.isfinite(f).all():
            raise ValueError("Invalid training feature cache")
        payload = {"hashes": hashes, "center": torch.from_numpy(f).mean(0).tolist()}
        (CACHE / (run + ".json")).write_text(json.dumps(payload))


def decode(path):
    p = ROOT / Path(path)
    expected = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}.get(p.suffix.lower())
    if not expected:
        raise Rejected("Unsupported format. Select JPEG or PNG.")
    if not p.is_file():
        raise Rejected("File not found.")
    if p.stat().st_size > 40 * 1024**2:
        raise Rejected("File larger than 40 MiB.")
    try:
        raw = p.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != expected:
                raise Rejected("File type does not match extension.")
            if im.width * im.height > 40_000_000 or getattr(im, "n_frames", 1) != 1:
                raise Rejected("Oversized or multi-frame image.")
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise Rejected("Corrupted image.")
        return image
    except Rejected:
        raise
    except (
        OSError,
        ValueError,
        SyntaxError,
        cv2.error,
        Image.DecompressionBombError,
    ) as exc:
        raise Rejected("Corrupted or unreadable image.") from exc


class OfflineDemo:
    def __init__(self, run=PAD):
        files = paths(run)
        asset = CACHE / (run + ".json")
        if not asset.exists():
            raise FileNotFoundError(
                "Run prepare() once with the original local study artifacts."
            )
        pack = json.loads(asset.read_text())
        if [digest(p) for p in files] != pack["hashes"]:
            raise ValueError(
                "Local model or calibration files changed. Recheck the bundle."
            )
        self.run = run
        self.center = torch.tensor(pack["center"], dtype=torch.float32)
        self.model, self.prep, self.state = restore(files[0].parent)
        self.metrics = json.loads(files[3].read_text())
        if self.metrics["run"] != run or self.metrics["temperature"] <= 0:
            raise ValueError("Calibration mismatch")
        self.net = models.efficientnet_b0(weights=None)
        self.net.load_state_dict(
            torch.load(files[-1], map_location="cpu", weights_only=True)
        )
        self.net.classifier = torch.nn.Identity()
        self.net.eval().requires_grad_(False)

    def clean(self, clinical):
        if clinical is None:
            return {}
        if not isinstance(clinical, dict) or set(clinical) - set(FIELDS):
            raise Rejected("Invalid metadata keys.")
        values = {}
        for k, v in clinical.items():
            if not pd.api.types.is_scalar(v):
                raise Rejected("Clinical fields must be single values.")
            if pd.isna(v) or str(v).strip().lower() in {
                "",
                "na",
                "unknown",
                "unk",
                "n/a",
            }:
                continue
            if k in NUM:
                try:
                    v = float(v)
                except (TypeError, ValueError) as e:
                    raise Rejected("Invalid numeric metadata.") from e
                if not np.isfinite(v) or v < 0 or (k == "age" and v > 120):
                    raise Rejected("Numeric field outside supported range.")
            values[k] = v
        if self.run != PAD and values:
            raise Rejected("Clinical fields require the PAD checkpoint.")
        return values

    def one(self, path, clinical=None, save_pdf=True):
        im = decode(path)
        values = self.clean(clinical)
        result = infer_loaded(
            self.run,
            im,
            values,
            self.model,
            self.prep,
            self.state,
            self.metrics,
            self.net,
            "efficientnet",
            self.center,
        )
        result["status"] = "abstain" if result["abstain"] else "research output"
        result["pdf"] = report(result) if save_pdf else None
        return result

    def batch(self, paths, metadata=None, save_pdf=True):
        """Process in input order using a shared loaded model. Never shift unmatched metadata."""
        paths = list(paths)
        rows = [None] * len(paths) if metadata is None else list(metadata)
        if len(paths) != len(rows) or not paths:
            raise ValueError("Supply one optional metadata record per image.")
        out = []
        for path, row in zip(paths, rows):
            try:
                out.append(self.one(path, row, save_pdf))
            except Rejected as e:
                out.append(dict(status="rejected", error=str(e), pdf=None))
        return out


def show(result):
    from IPython.display import display

    if result["status"] == "rejected":
        print("Rejected:", result["error"])
        return
    print(result["recommendation"])
    if result["reasons"]:
        print("Reasons:", ", ".join(result["reasons"]))
    print("Input  |  Grad-CAM  |  Grad-CAM++ (weak randomization response)")
    display(Image.fromarray(np.hstack(list(result["visuals"].values()))))
    print(
        f"Pre-abstention top class: {result['top']}  |  Calibrated confidence: {result['probability']:.2%}"
    )
    if result["risk"] is not None:
        print(
            f"Binary malignant-label probability: {result['risk']:.2%} (research labels only)"
        )
    print(
        f"Quality: {result['quality']} {result['warnings']}  |  Clinical fields: {result['available']}"
    )
    print(
        f"Entropy: {result['entropy']:.4f}  |  Limit: {result['entropy_limit']:.4f}  |  MC variance: {result['variance']:.6f}"
    )
    if result["pdf"]:
        print("Private report:", result["pdf"])


def dashboard():
    import ipywidgets as w
    from IPython.display import display, clear_output

    selector = w.Dropdown(
        options=list(CHOICES.items()), description="Model", layout=w.Layout(width="98%")
    )
    files = w.Textarea(
        description="Images",
        placeholder="One local JPEG or PNG path per line",
        layout=w.Layout(width="98%"),
    )
    records = w.Textarea(
        description="PAD fields",
        placeholder="Optional JSON list, one object or null per image. Use only genuine matching fields.",
        layout=w.Layout(width="98%"),
    )
    go = w.Button(description="Run + save PDFs", button_style="primary")
    output = w.Output()

    def update(change):
        records.value = ""
        records.disabled = selector.value != PAD

    selector.observe(update, names="value")

    def execute(_):
        with output:
            clear_output(wait=True)
            items = [
                line.strip().strip('"')
                for line in files.value.splitlines()
                if line.strip()
            ]
            if not items:
                print("Select at least one image.")
                return
            try:
                data = json.loads(records.value) if records.value.strip() else None
                if data is not None and not isinstance(data, list):
                    raise ValueError("Use a JSON list aligned to input order.")
                results = OfflineDemo(selector.value).batch(items, data)
                for i, r in enumerate(results, 1):
                    print("Sample", i)
                    show(r)
            except (OSError, ValueError) as e:
                print("Check local model assets and input format:", str(e))

    go.on_click(execute)
    display(
        w.HTML(
            "<b>Private research demonstration</b> &nbsp; No clinical validation. Consult a qualified clinician."
        ),
        selector,
        files,
        records,
        go,
        output,
    )
    return selector, files, records, go
