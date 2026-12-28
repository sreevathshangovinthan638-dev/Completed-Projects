import json

import pandas as pd

from .evaluate import evaluate
from .experiments import experiments
from .train import ROOT, setup


def compare():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for sub in ["results/visualizations", "results/comparisons"]:
        (ROOT / sub).mkdir(exist_ok=True, parents=True)
    rows = []
    for cfg in experiments():
        path = setup(cfg) / "run.json"
        if not path.exists():
            continue
        info = json.loads(path.read_text())
        if info["status"] != "trained":
            continue
        rows.append(
            dict(
                **cfg,
                **evaluate(cfg),
                val_macro_f1=info["validation_macro_f1"],
                seconds=info["elapsed_seconds"],
            )
        )
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / "results/comparisons/runs.csv", index=False)
    if not rows:
        return
    for name, g in [
        ("ablation", df[df.budget == "full"]),
        ("architectures", df[(df.budget == "small") & (df.dataset == "pad")]),
        ("sources", df[df.budget == "small"]),
    ]:
        if g.empty:
            continue
        table = g.groupby(["dataset", "arch", "fusion"])[
            ["accuracy", "macro_f1", "val_macro_f1", "ece", "seconds"]
        ].agg(["mean", "std", "count"])
        table.to_csv(ROOT / "results/comparisons" / f"{name}.csv")
        table[["accuracy", "macro_f1"]].xs("mean", axis=1, level=1).plot.barh(
            figsize=(9, 5), xlim=(0, 1), color=["teal", "darkorange"]
        )
        plt.tight_layout()
        plt.savefig(ROOT / "results/visualizations" / f"{name}.png")
        plt.close()
    print(df[["run", "accuracy", "macro_f1", "val_macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    compare()
