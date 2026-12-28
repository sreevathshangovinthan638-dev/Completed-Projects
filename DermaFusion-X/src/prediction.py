import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .dataset import FIELDS, ROOT
from .evaluate import mc
from .image_quality import quality
from .train import cohort, encode, restore
from .vision import backbone, read, transform


def attribution(net, arch, model, x, c, q, cls=None):
    x = x.detach().requires_grad_(True)
    if arch == "vit":
        f = net(x)
    else:
        layer = (
            net.features
            if arch == "efficientnet"
            else torch.nn.Sequential(*list(net.children())[:-2])
        )
        a = layer(x)
        f = a.mean((2, 3))
    logits = model(f, c, q)
    cls = int(logits.argmax()) if cls is None else cls
    if arch == "vit":
        grad = torch.autograd.grad(logits[0, cls], x)[0]
        maps = {"Input gradient": (grad * x).abs().sum(1)[0]}
    else:
        grad = torch.autograd.grad(logits[0, cls], a)[0]
        alpha = grad.square() / (
            2 * grad.square() + a.sum((2, 3), keepdim=True) * grad.pow(3) + 1e-10
        )
        maps = {
            "Grad-CAM": (grad.mean((2, 3), keepdim=True) * a).sum(1)[0].relu(),
            "Grad-CAM++": ((alpha * grad.relu()).sum((2, 3), keepdim=True) * a)
            .sum(1)[0]
            .relu(),
        }
    result = {}
    for k, v in maps.items():
        v = v.detach().numpy()
        result[k] = cv2.resize(v / (v.max() + 1e-9), (224, 224))
    return f.detach(), result


def shapley(model, prep, x, q, row, cls):
    # Permutation SHAP with a completely missing reference. Mask a whole field together.
    fields = [k for k in FIELDS if pd.notna(row[k])]
    if not fields or model.mode == "image":
        return {}
    rng = np.random.default_rng(42)
    orders = [rng.permutation(fields) for _ in range(64)]
    batch = []
    for order in orders:
        current = dict.fromkeys(FIELDS, np.nan)
        batch.append(current.copy())
        for key in order:
            current[key] = row[key]
            batch.append(current.copy())
    c, _ = encode(pd.DataFrame(batch), prep)
    with torch.no_grad():
        prob = (
            model(x.expand(len(c), -1), c, q.expand(len(c), 1))
            .softmax(1)[:, cls]
            .numpy()
        )
    delta = np.diff(prob.reshape(len(orders), -1), axis=1)
    values = {k: 0.0 for k in fields}
    for order, changes in zip(orders, delta):
        for k, value in zip(order, changes):
            values[k] += float(value) / len(orders)
    assert abs(sum(values.values()) - (prob[len(fields)] - prob[0])) < 1e-5
    return values


def predict(run, image=None, clinical=None):
    if Path(run).name != run or run in (".", ".."):
        raise ValueError("Expected a local experiment name")
    folder = ROOT / "models/checkpoints" / run
    import hashlib

    from .dataset import MASTER

    info_run = json.loads((folder / "run.json").read_text())
    if info_run["version"] != hashlib.sha256(MASTER.read_bytes()).hexdigest():
        raise ValueError("Use the original matching dataset version")
    cfg = info_run["config"]
    metrics = json.loads((ROOT / "results/metrics" / run / "metrics.json").read_text())
    model, prep, state = restore(folder)
    if model.mode == "clinical":
        raise ValueError("Select a model with an image branch")
    d = cohort(cfg["dataset"], cfg["budget"])
    if image is None:
        sample = d[d.split == "validation"].iloc[0]
        image = sample.image_path
        clinical = sample[FIELDS].to_dict()
    arch = cfg["arch"]
    from .vision import features

    center = features(d[d.split == "train"], arch).mean(0)
    return infer_loaded(
        run,
        read(image),
        clinical,
        model,
        prep,
        state,
        metrics,
        backbone(arch),
        arch,
        center,
    )


def infer_loaded(run, im, clinical, model, prep, state, metrics, net, arch, center):
    """Shared online-independent forward path for a decoded BGR photograph."""
    row = {k: (clinical or {}).get(k, np.nan) for k in FIELDS}
    c, _ = encode(pd.DataFrame([row]), prep)
    info = quality(im)
    q = torch.tensor([[info["image_quality_score"]]], dtype=torch.float32)
    x = transform(im, arch)[None]
    f, maps = attribution(net, arch, model, x, c, q)
    arr = (f, c, q)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        avg, var, entropy = mc(model, arr, metrics["temperature"])
    with torch.no_grad():
        z = model(*arr)
        p = (z / metrics["temperature"]).softmax(1)[0].numpy()
        cls = int(p.argmax())
        scores = [
            1 - float(z.softmax(1).max()),
            float(-z.logsumexp(1)),
            float((f - center).norm()),
        ]
    unsupported = bool(np.any(np.array(scores) > metrics["ood_limits"]))
    reasons = []
    if unsupported:
        reasons.append("Unfamiliar input")
    if entropy[0] > metrics["unc_limit"]:
        reasons.append("High uncertainty")
    if info["quality"] == "Poor":
        reasons.append("Poor quality")
    abstain = bool(reasons)
    names = state["names"]
    risk = (
        float(p[names.index("malignant")])
        if set(names) == {"malignant", "benign"}
        else None
    )
    attrib = shapley(model, prep, f, q, row, cls)
    rgb = cv2.cvtColor(cv2.resize(im, (224, 224)), cv2.COLOR_BGR2RGB)
    visuals = {"Input": rgb}
    for key, heat in maps.items():
        color = cv2.applyColorMap((heat * 255).astype("uint8"), cv2.COLORMAP_TURBO)[
            :, :, ::-1
        ]
        visuals[key] = cv2.addWeighted(rgb, 0.55, color, 0.45, 0)
    return dict(
        run=run,
        reasons=reasons,
        recommendation="Abstain and refer for professional review"
        if abstain
        else "Research output only. Seek professional review",
        probabilities=dict(zip(names, map(float, p))),
        temperature=metrics["temperature"],
        entropy_limit=metrics["unc_limit"],
        mc_mean=dict(zip(names, map(float, avg[0]))),
        quality=info["quality"],
        warnings=info["warnings"],
        top=names[cls],
        probability=float(p[cls]),
        risk=risk,
        entropy=float(entropy[0]),
        variance=float(var[0]),
        unsupported=unsupported,
        abstain=bool(abstain),
        available=sum(pd.notna(v) for v in row.values()),
        values=attrib,
        visuals=visuals,
        mc_class=names[int(avg.argmax())],
    )


def report(result):
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    identifier = uuid.uuid4().hex[:12]
    path = ROOT / "reports/prediction_reports" / f"{identifier}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(path), pagesize=(595, 842))

    def line(x, y, text, size=11, bold=False, color="#17324a"):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.drawString(x, y, str(text))

    line(36, 790, "DermaFusion-X", 24, True)
    line(
        36,
        766,
        "RESEARCH ONLY   /   "
        + identifier
        + "   /   "
        + datetime.now().isoformat(timespec="minutes"),
        10,
    )
    line(
        36,
        732,
        "Abstain - review required"
        if result["abstain"]
        else "Research output - review required",
        16,
        True,
        "#a04420",
    )
    line(36, 710, result["run"])
    if result.get("reasons"):
        line(
            36,
            694,
            "Refer for review   /   " + "   /   ".join(result["reasons"]),
            9,
            True,
            "#a04420",
        )
    for i, (label, im) in enumerate(result["visuals"].items()):
        pdf.drawImage(ImageReader(Image.fromarray(im)), 36 + 176 * i, 518, 164, 164)
        line(36 + 176 * i, 499, label, 10, True)
    risk = result["risk"]
    for i, text in enumerate(
        [
            "Model top class (before abstention)   %s   %.1f%%"
            % (result["top"], 100 * result["probability"]),
            "Calibrated malignant class probability   "
            + ("Unavailable for this task" if risk is None else f"{risk:.1%}"),
            "MC entropy   %.3f      Mean variance   %.5f      Unfamiliar input flag   %s"
            % (result["entropy"], result["variance"], result["unsupported"]),
            "Quality   " + result["quality"] + "   " + result["warnings"],
            "Clinical fields supplied   "
            + str(result["available"])
            + " / "
            + str(len(FIELDS)),
        ]
    ):
        line(36, 462 - 22 * i, text)
    line(36, 330, "Clinical contributions to raw top-class probability", 12, True)
    if not result["values"]:
        line(36, 303, "No clinical attribution available")
    for i, (name, value) in enumerate(
        sorted(result["values"].items(), key=lambda x: -abs(x[1]))[:7]
    ):
        line(36, 305 - 20 * i, name, 10)
        pdf.setFillColor("#187673" if value >= 0 else "#bf5838")
        pdf.rect(320, 304 - 20 * i, value * 145, 8, fill=1, stroke=0)
        line(470, 305 - 20 * i, f"{value:+.4f}", 10)
    line(
        36,
        112,
        "Educational prototype. No clinical validation. Consult a qualified clinician.",
        11,
        True,
    )
    line(
        36,
        91,
        "Heatmaps and feature contributions show model sensitivity. They cannot confirm a diagnosis.",
        10,
    )
    line(
        36,
        72,
        "The unfamiliar-input flag may miss unsupported cases. Keep this image and report private.",
        10,
    )
    if "Grad-CAM++" in result["visuals"]:
        line(
            36,
            52,
            "Grad-CAM++ remained similar after classifier randomization. Interpret with caution.",
            10,
        )
    pdf.save()
    return path


def dashboard():
    import ipywidgets as w
    from IPython.display import clear_output, display

    runs = sorted(
        p.parent.name
        for p in (ROOT / "results/metrics").glob("*/metrics.json")
        if "_clinical_" not in p.parent.name
    )
    if not runs:
        print("Evaluate an image model first.")
        return

    selected = "pad_efficientnet_quality_full_43"
    choose = w.Dropdown(
        options=runs,
        value=selected if selected in runs else runs[0],
        description="Model",
        layout=w.Layout(width="96%"),
    )
    image = w.Text(
        description="Image path",
        placeholder="Blank uses the validation example",
        layout=w.Layout(width="96%"),
    )
    age = w.Text(description="Age", placeholder="Optional years")
    sex = w.Dropdown(options=["", "MALE", "FEMALE"], description="Sex")
    site = w.Dropdown(options=[""], description="Site")
    go = w.Button(description="Predict + PDF", button_style="primary")
    out = w.Output()

    def update_fields(change=None):
        image_only = "_image_" in choose.value
        for control in [age, sex, site]:
            control.disabled = image_only
        age.value = ""
        prep = ROOT / "models/checkpoints" / choose.value / "prep.joblib"
        if not image_only and prep.exists():
            import joblib

            encoder = joblib.load(prep)[2]
            for widget, levels in zip([sex, site], encoder.categories_):
                widget.options = [""] + [str(v) for v in levels if str(v) != "Unknown"]
                widget.value = ""
        else:
            sex.value = site.value = ""

    choose.observe(update_fields, names="value")
    update_fields()

    def show(_):
        with out:
            clear_output()
            if not image.value and any([age.value, sex.value, site.value]):
                print("Supply an image path for custom clinical inputs.")
                return
            if age.value and (not age.value.isdecimal() or int(age.value) > 120):
                print("Enter age in whole years from 0 to 120, or leave it blank.")
                return
            fields = {
                "age": float(age.value) if age.value else np.nan,
                "sex": sex.value or np.nan,
                "anatomical_site": site.value or np.nan,
            }
            try:
                r = predict(choose.value, image.value or None, fields)
            except (ValueError, FileNotFoundError) as exc:
                print(exc)
                return
            print(
                "ABSTAIN - professional review required"
                if r["abstain"]
                else "Research output - professional review required"
            )
            if "Grad-CAM++" in r["visuals"]:
                print(
                    "Grad-CAM++ was insensitive to classifier randomization in the PAD check."
                )
            print("   |   ".join(r["visuals"]))
            display(Image.fromarray(np.hstack(list(r["visuals"].values()))))
            print(f"Top class before rejection: {r['top']} ({r['probability']:.1%})")
            if r["risk"] is not None:
                print(f"Calibrated malignant-class probability: {r['risk']:.1%}")
            print(
                f"Quality: {r['quality']} {r['warnings']}    |    Entropy: {r['entropy']:.3f}    |    Mean variance: {r['variance']:.4f}"
            )
            print(
                "Potentially unsupported input"
                if r["unsupported"]
                else "No unfamiliar-input warning. Unsupported cases may still pass."
            )
            print(
                "Image-only experiment"
                if "_image_" in choose.value
                else f"Clinical fields supplied: {r['available']} / {len(FIELDS)}"
            )
            if r["values"]:
                import matplotlib.pyplot as plt

                v = pd.Series(r["values"]).sort_values()
                fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
                ax.barh(
                    v.index,
                    v.values,
                    color=["#187673" if a >= 0 else "#bf5838" for a in v],
                )
                ax.set_title("Clinical contributions to raw top-class probability")
                ax.axvline(0, color="gray", lw=0.8)
                display(fig)
                plt.close(fig)
            print("Private PDF saved locally", report(r))

    go.on_click(show)
    display(
        w.HTML(
            "<b>DermaFusion-X &nbsp; | &nbsp; Educational research only</b><br>Use a local photo with matching fields, or leave all fields blank for an example. No clinical validation."
        ),
        choose,
        image,
        age,
        sex,
        site,
        go,
        out,
    )
    return go
