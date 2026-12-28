import hashlib
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import f1_score

from .cohort import cohort
from .dataset import MASTER
from .model import Head, encode
from .vision import ROOT, features


def environment():
    return dict(
        cpu=platform.processor(),
        ram_gb=round(psutil.virtual_memory().total / 1e9, 2),
        free_gb=round(psutil.disk_usage(str(ROOT)).free / 1e9),
        cuda=torch.cuda.is_available(),
        torch=str(torch.__version__),
        python=platform.python_version(),
        pandas=pd.__version__,
    )


def run_id(cfg):
    return "_".join(
        str(cfg[k]) for k in ("dataset", "arch", "fusion", "budget", "seed")
    ) + ("_aug" if cfg.get("augment") else "")


def setup(cfg):
    folder = ROOT / "models/checkpoints" / run_id(cfg)
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def tensors(d, cfg, prep=None, mode="clean"):
    c, prep = encode(d, prep)
    x = (
        features(d, cfg["arch"], cfg["batch_size"], cfg["device"], mode, cfg["seed"])
        if cfg["fusion"] != "clinical"
        else torch.zeros(len(d), 1)
    )
    q = torch.tensor(d.image_quality_score.values, dtype=torch.float32)[:, None]
    return (x, c, q), prep


def take(arr, idx):
    idx = np.array(idx, copy=True) if isinstance(idx, np.ndarray) else idx
    return tuple(a[idx] for a in arr)


def restore(folder):
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    model = Head(*state["dims"])
    model.load_state_dict(state["model"])
    return model.eval(), joblib.load(folder / "prep.joblib"), state


def train(cfg, resume=False):
    folder = setup(cfg)
    record = folder / "run.json"
    version = hashlib.sha256(MASTER.read_bytes()).hexdigest()
    if record.exists():
        prev = json.loads(record.read_text())
        if prev["version"] != version or prev["config"] != cfg:
            raise ValueError(
                "Run ID already used with different configuration or data. Choose another seed or archive this run."
            )
        if prev["status"] == "trained":
            restore(folder)
            return folder
        if not resume:
            raise ValueError("Use --resume for interrupted run")
    start = time.monotonic()
    info = dict(
        config=cfg,
        hardware=environment(),
        version=version,
        status="running",
        checkpoint=str(folder.relative_to(ROOT)),
    )
    record.write_text(json.dumps(info, indent=2))
    try:
        d = cohort(cfg["dataset"], cfg["budget"])
        if cfg["fusion"] != "image" and not d.metadata_available.any():
            raise ValueError("No paired metadata")
        if cfg["fusion"] == "clinical":
            d = d[d.metadata_available].reset_index(drop=True)
        names = sorted(d.standardized_diagnosis.unique())
        y = torch.tensor([names.index(v) for v in d.standardized_diagnosis])
        tr = np.where(d.split == "train")[0]
        va = np.where(d.split == "validation")[0]
        arr, prep = tensors(d, cfg)
        joblib.dump(prep, folder / "prep.joblib")
        if cfg.get("augment") and cfg["fusion"] != "clinical":
            aug, _ = tensors(d.iloc[tr], cfg, prep, "aug")
            arr = tuple(torch.cat([a, b]) for a, b in zip(arr, aug))
            y = torch.cat([y, y[tr]])
            tr = np.r_[tr, np.arange(len(d), len(y))]
        torch.manual_seed(cfg["seed"])
        dims = (arr[0].shape[1], arr[1].shape[1], len(names), cfg["fusion"])
        model = Head(*dims)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", patience=2, factor=0.5
        )
        counts = torch.bincount(y[tr], minlength=len(names))
        assert (counts > 0).all()
        loss = torch.nn.CrossEntropyLoss(weight=(counts.float().mean() / counts).sqrt())
        best = -1.0
        history = []
        last = folder / "last.pt"
        if resume and last.exists():
            obj = torch.load(last, weights_only=True)
            model.load_state_dict(obj["model"])
            opt.load_state_dict(obj["optimizer"])
            sched.load_state_dict(obj["schedule"])
            history, best = obj["history"], obj["best"]
            torch.set_rng_state(obj["rng"])
        for epoch in range(len(history), cfg["epochs"]):
            model.train()
            losses = []
            correct = 0
            for ids in torch.tensor(tr)[torch.randperm(len(tr))].split(
                cfg["batch_size"]
            ):
                opt.zero_grad()
                logits = model(*take(arr, ids))
                l = loss(logits, y[ids])
                if not torch.isfinite(l):
                    raise ArithmeticError("Nonfinite loss")
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(l.item())
                correct += int((logits.argmax(1) == y[ids]).sum())
            model.eval()
            with torch.no_grad():
                v = model(*take(arr, va))
                score = float(
                    f1_score(y[va], v.argmax(1), average="macro", zero_division=0)
                )
                history.append(
                    dict(
                        epoch=epoch + 1,
                        loss=float(np.mean(losses)),
                        accuracy=correct / len(tr),
                        val_loss=float(loss(v, y[va])),
                        val_accuracy=float((v.argmax(1) == y[va]).float().mean()),
                        val_macro_f1=score,
                        ram_pct=psutil.virtual_memory().percent,
                        lr=opt.param_groups[0]["lr"],
                    )
                )
            sched.step(score)
            if score > best:
                best = score
                torch.save(
                    dict(
                        model=model.state_dict(),
                        dims=dims,
                        names=names,
                        epoch=epoch + 1,
                    ),
                    folder / "best.pt",
                )
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    schedule=sched.state_dict(),
                    history=history,
                    best=best,
                    rng=torch.get_rng_state(),
                ),
                folder / "next.pt",
            )
            (folder / "next.pt").replace(last)
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            if epoch + 1 - np.argmax([r["val_macro_f1"] for r in history]) - 1 >= 5:
                break
        restore(folder)
        info.update(
            status="trained",
            validation_macro_f1=best,
            epochs=len(history),
            train=len(tr),
            validation=len(va),
        )
        print(folder.name, info["status"], best, flush=True)
    except BaseException as exc:
        info.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            reason=type(exc).__name__,
        )
        raise
    finally:
        info["elapsed_seconds"] = time.monotonic() - start
        record.write_text(json.dumps(info, indent=2))
    return folder
