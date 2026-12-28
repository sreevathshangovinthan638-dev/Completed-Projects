import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn import metrics as sk

from .dataset import FIELDS
from .train import MASTER, ROOT, cohort, hashlib, restore, setup, take, tensors


def temperature(z, y):
    def objective(t):
        return float(torch.nn.functional.cross_entropy(z / t, y))

    return float(minimize_scalar(objective, bounds=(0.1, 10), method="bounded").x)


def calibration(y, p):
    conf = p.max(1)
    hit = p.argmax(1) == y
    reliability = []
    for i in range(10):
        sel = np.minimum((10 * conf).astype(int), 9) == i
        if sel.any():
            reliability.append((conf[sel].mean(), hit[sel].mean(), sel.mean()))
    ece = sum(abs(c - a) * w for c, a, w in reliability)
    return dict(
        ece=float(ece),
        brier=float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean()),
        nll=float(sk.log_loss(y, p, labels=np.arange(p.shape[1]))),
    ), np.array(reliability)


@torch.no_grad()
def mc(model, arr, t, passes=30):
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    probs = torch.stack([(model(*arr) / t).softmax(1) for _ in range(passes)])
    model.eval()
    mean = probs.mean(0)
    return (
        mean.numpy(),
        probs.var(0).mean(1).numpy(),
        (-(mean * mean.clamp_min(1e-9).log()).sum(1)).numpy(),
    )


def masks(arr, partial=False):
    x, c, q = arr
    c = c.clone()
    if partial:
        c[:, 0] = 0
        c[:, -len(FIELDS)] = 1
    else:
        c.zero_()
        c[:, -len(FIELDS) :] = 1
    return x, c, q


def evaluate(cfg):
    folder = setup(cfg)
    info = json.loads((folder / "run.json").read_text())
    assert (
        info["status"] == "trained"
        and info["config"] == cfg
        and info["version"] == hashlib.sha256(MASTER.read_bytes()).hexdigest()
    )
    target = ROOT / "results/metrics" / folder.name
    target.mkdir(exist_ok=True, parents=True)
    if (target / "metrics.json").exists():
        return json.loads((target / "metrics.json").read_text())
    torch.manual_seed(cfg["seed"])
    model, prep, state = restore(folder)
    names = state["names"]
    d = cohort(cfg["dataset"], cfg["budget"])
    if cfg["fusion"] == "clinical":
        d = d[d.metadata_available].reset_index(drop=True)
    if cfg["dataset"] == "external":
        ext = cohort("isicbinary", cfg["budget"])
        d = pd.concat(
            [d[d.split != "test"], ext[ext.split == "test"]], ignore_index=True
        )
    arr, _ = tensors(d, cfg, prep)
    test = d[d.split == "test"].copy()
    va = d.index[d.split == "validation"]
    val = take(arr, va.to_numpy())
    xt = take(arr, test.index.to_numpy())
    labels = np.array([names.index(i) for i in d.standardized_diagnosis])
    y = labels[test.index]
    with torch.no_grad():
        zv = model(*val)
        t = temperature(zv, torch.tensor(labels[va]))
        center = arr[0][d.index[d.split == "train"].to_numpy(copy=True)].mean(0)

        def scores(inputs):
            z = model(*inputs)
            return np.column_stack(
                [
                    (1 - z.softmax(1).max(1).values).numpy(),
                    -z.logsumexp(1).numpy(),
                    (inputs[0] - center).norm(dim=1).numpy(),
                ]
            )

        cutoff = np.quantile(scores(val), 0.95, axis=0)
        start = time.perf_counter()
        z = model(*xt)
        latency = (time.perf_counter() - start) * 1000 / len(y)
        raw = z.softmax(1).numpy()
        p = (z / t).softmax(1).numpy()
        pred = p.argmax(1)
        ok = pred == y
        unc_limit = float(np.quantile(mc(model, val, t)[2], 0.9))
        mean, var, entropy = mc(model, xt, t)
        accepted = entropy <= unc_limit
        risk = 1 - (mean.argmax(1) == y)[np.argsort(entropy)].cumsum() / np.arange(
            1, len(y) + 1
        )
        ood = scores(xt)
        extra = {}
        if cfg["fusion"] not in ("image", "clinical"):
            for key, partial in [("no_clinical", False), ("no_age", True)]:
                extra[key] = float(
                    (model(*masks(xt, partial)).argmax(1).numpy() == y).mean()
                )
    before, rel0 = calibration(y, raw)
    after, rel1 = calibration(y, p)
    matrix = sk.confusion_matrix(y, pred, labels=range(len(names)))
    pd.DataFrame(matrix, index=names, columns=names).to_csv(target / "confusion.csv")
    rep = pd.DataFrame(
        sk.classification_report(
            y,
            pred,
            labels=range(len(names)),
            target_names=names,
            zero_division=0,
            output_dict=True,
        )
    ).T
    rep.to_csv(target / "classification.csv")
    aucs = []
    aps = []
    specs = []
    curves = {}
    for i, name in enumerate(names):
        b = y == i
        if not b.any() or b.all():
            continue
        aucs.append(sk.roc_auc_score(b, p[:, i]))
        aps.append(sk.average_precision_score(b, p[:, i]))
        specs.append((pred[~b] != i).mean())
        curves[name] = (
            sk.roc_curve(b, p[:, i])[:2],
            sk.precision_recall_curve(b, p[:, i])[:2],
        )
    out = dict(
        run=folder.name,
        n=len(y),
        accuracy=float(ok.mean()),
        balanced_accuracy=float(sk.balanced_accuracy_score(y, pred)),
        macro_f1=float(sk.f1_score(y, pred, average="macro", zero_division=0)),
        specificity_macro=float(np.mean(specs)),
        auroc_macro=float(np.mean(aucs)),
        auprc_macro=float(np.mean(aps)),
        head_ms=latency,
        parameters=sum(v.numel() for v in model.parameters()),
        temperature=t,
        unc_limit=unc_limit,
        coverage=float(accepted.mean()),
        selective_accuracy=float((mean.argmax(1)[accepted] == y[accepted]).mean())
        if accepted.any()
        else None,
        ood_limits=cutoff.tolist(),
        flagged=float((ood > cutoff).any(1).mean()),
        **{"raw_" + k: v for k, v in before.items()},
        **after,
        **extra,
    )
    np.savez(
        target / "uncertainty.npz",
        mean=mean,
        variance=var,
        entropy=entropy,
        risk=risk,
        correct=ok,
        ood=ood,
    )
    test["correct"] = ok
    test["age_band"] = pd.cut(test.age, [0, 30, 50, 70, 120])
    groups = []
    for key in [
        "sex",
        "age_band",
        "skin_type",
        "anatomical_site",
        "dataset_source",
        "quality",
    ]:
        for group, g in test.groupby(key, observed=True):
            groups.append(
                [key, group, len(g), g.correct.mean() if len(g) >= 20 else None]
            )
    pd.DataFrame(groups, columns=["field", "group", "n", "accuracy"]).to_csv(
        target / "subgroups.csv", index=False
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    h = pd.read_csv(folder / "history.csv")
    h[["loss", "val_loss"]].plot(ax=ax[0, 0], title="Weighted loss")
    h[["accuracy", "val_accuracy"]].plot(ax=ax[0, 1], title="Accuracy")
    ax[0, 2].imshow(matrix, cmap="Blues")
    ax[0, 2].set(
        xticks=range(len(names)),
        xticklabels=names,
        yticks=range(len(names)),
        yticklabels=names,
        title="True rows / predicted columns",
    )
    ax[0, 2].tick_params(axis="x", rotation=60)
    ax[0, 3].plot([0, 1], [0, 1], "k--")
    for r, label in [(rel0, "Raw"), (rel1, "Scaled")]:
        ax[0, 3].plot(r[:, 0], r[:, 1], ".-", label=label)
    ax[0, 3].legend()
    ax[0, 3].set_title("Reliability")
    for name, (roc, pr) in curves.items():
        ax[1, 0].plot(*roc, label=name)
        ax[1, 1].plot(pr[1], pr[0])
    ax[1, 0].legend(fontsize=7)
    ax[1, 2].hist([entropy[ok], entropy[~ok]], label=["Correct", "Error"])
    ax[1, 2].legend()
    ax[1, 3].plot(np.arange(1, len(y) + 1) / len(y), risk)
    for a, title in zip(
        ax[1], ["ROC", "Precision vs recall", "MC entropy", "Risk vs coverage"]
    ):
        a.set_title(title)
    fig.suptitle(folder.name)
    fig.savefig(target / "evaluation.png")
    plt.close(fig)
    (target / "metrics.json").write_text(json.dumps(out, indent=2))
    print(folder.name, out["accuracy"], out["macro_f1"], flush=True)
    return out
