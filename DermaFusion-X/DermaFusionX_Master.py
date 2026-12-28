"""S49 research workflow. Importing this module does not train a model."""

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def audit():
    import subprocess
    import sys

    from src.train import environment

    print(json.dumps(environment(), indent=2))
    for folder in [
        "datasets",
        "src",
        "models",
        "notebooks",
        "results",
        "reports",
        "research_papers",
    ]:
        print(folder, sum(p.is_file() for p in (ROOT / folder).rglob("*")))
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


def verify():
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(ROOT / "notebooks/DermaFusionX_Master.ipynb", as_version=4)
    nbformat.validate(nb)
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            assert i and nb.cells[i - 1].cell_type == "markdown"
            compile(cell.source, "master", "exec")
    NotebookClient(
        nb,
        kernel_name="python3",
        timeout=600,
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    print("Master notebook passed")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices="audit environment datasets metadata preprocess train evaluate explain uncertainty report verify compare robustness reliability all".split(),
        default="audit",
    )
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    p.add_argument("--dataset", choices="pad isic mel combined external".split())
    p.add_argument("--arch", choices=["efficientnet", "resnet", "vit"])
    p.add_argument(
        "--fusion",
        choices="clinical image concat attention gate missing quality".split(),
    )
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--budget", choices=["full", "small", "smoke"])
    for k in ["batch-size", "epochs", "seed"]:
        p.add_argument("--" + k, type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--image", type=Path)
    for flag in ["resume", "smoke", "augment", "refresh"]:
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    for k in cfg:
        if getattr(a, k, None) is not None and k != "augment":
            cfg[k] = getattr(a, k)
    if a.smoke:
        cfg.update(budget="smoke", epochs=1)
    if a.augment:
        cfg["augment"] = True
    if cfg["dataset"] == "mel" and not a.fusion:
        cfg["fusion"] = "image"
    if min(cfg["batch_size"], cfg["epochs"], cfg["lr"]) <= 0:
        p.error("Batch size, epochs and learning rate must be positive")
    m = a.mode
    if m == "reliability":
        from src.research import run

        print(json.dumps(run(), indent=2))
        return
    if m in (
        "all",
        "datasets",
        "preprocess",
        "metadata",
        "compare",
        "evaluate",
        "train",
        "uncertainty",
        "explain",
        "report",
        "robustness",
    ):
        for sub in [
            "results/visualizations",
            "results/comparisons",
            "results/dataset_analysis",
            "models/checkpoints",
            "reports/prediction_reports",
        ]:
            (ROOT / sub).mkdir(exist_ok=True, parents=True)
    if m in ("audit", "environment", "all"):
        audit()
    if m == "verify":
        verify()
    if m == "metadata" or (
        m == "all"
        and (
            a.refresh
            or not (ROOT / "datasets/additional_metadata/HAM10000/archive.csv").exists()
        )
    ):
        from src.metadata import archive, download

        download()
        archive()
    if m in ("datasets", "preprocess", "all"):
        from src.dataset import build, eda
        from src.image_quality import OUT, scan

        if a.refresh or not (OUT / "inventory.csv").exists():
            scan()
        if a.refresh or not all(
            (ROOT / f"reports/{k}_manifest.csv").exists()
            for k in ["pad", "mel", "isic"]
        ):
            from src.dermafusion import audit as manifests

            manifests(refresh=True)
        eda(build())
    if m in ("train", "all"):
        from src.train import train

        train(cfg, a.resume)
    if m in ("evaluate", "uncertainty", "all"):
        from src.evaluate import evaluate

        print(json.dumps(evaluate(cfg), indent=2))
    if m == "compare":
        from src.compare import compare
        from src.experiments import experiments, train

        for config in experiments():
            train(config, a.resume)
        compare()
    if m == "robustness":
        from src.robustness import robustness

        robustness()
    if m in ("explain", "report", "all") and cfg["fusion"] != "clinical":
        from src.prediction import predict, report
        from src.train import run_id

        r = predict(run_id(cfg), a.image.resolve() if a.image else None)
        print({k: v for k, v in r.items() if k != "visuals"})
        print(report(r))


if __name__ == "__main__":
    main()
