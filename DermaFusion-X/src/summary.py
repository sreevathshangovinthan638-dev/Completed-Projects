"""Publish aggregate research metrics only, without patient IDs, rows or images."""

import json

import pandas as pd

from .train import ROOT


def summary():
    rows = []
    for path in sorted((ROOT / "results/metrics").glob("*/metrics.json")):
        item = json.loads(path.read_text())
        if "_smoke_" in item["run"]:
            continue
        folder = ROOT / "models/checkpoints" / item["run"]
        info = json.loads((folder / "run.json").read_text())
        if info["status"] != "trained":
            raise ValueError("Unverified run")
        df = pd.read_csv(path.parent / "classification.csv", index_col=0)
        row = dict(
            run=item["run"],
            train=info["train"],
            val=info["validation"],
            test=item["n"],
            epochs=info["epochs"],
            seconds=info["elapsed_seconds"],
            validation_f1=info["validation_macro_f1"],
            precision=df.loc["macro avg", "precision"],
            recall=df.loc["macro avg", "recall"],
        )
        for k in [
            "accuracy",
            "macro_f1",
            "specificity_macro",
            "auroc_macro",
            "auprc_macro",
            "raw_ece",
            "ece",
            "brier",
            "nll",
            "coverage",
            "selective_accuracy",
            "parameters",
            "head_ms",
        ]:
            row[k] = item[k]
        rows.append(row)

    def table(cols):
        lines = ["| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)]
        for row in rows:
            values = [row[k] for k in cols]
            lines.append(
                "| "
                + " | ".join(
                    f"{v:.4f}" if isinstance(v, float) else str(v) for v in values
                )
                + " |"
            )
        return "\n".join(lines)

    text = [
        "# Aggregate experiment log",
        "The last number in a run name is the seed. Full and small are different budgets. Each checkpoint is stored locally under models/checkpoints followed by the run name. The training time includes cache misses inside a job and excludes prior feature extraction. Head latency excludes image decoding and encoding. See [training](TRAINING_REPORT.md) for settings.",
        "## Training and selection",
        table(
            "run train val test epochs seconds validation_f1 parameters head_ms".split()
        ),
        "## Held-out metrics",
        "Precision, recall (sensitivity), specificity, F1, AUROC and average precision are macro averages. Recall here is balanced accuracy.",
        table(
            "run accuracy precision recall macro_f1 specificity_macro auroc_macro auprc_macro".split()
        ),
        "## Calibration and uncertainty",
        "Coverage uses the validation entropy threshold. Selective accuracy uses MC mean probabilities on the accepted subset.",
        table("run raw_ece ece brier nll coverage selective_accuracy".split()),
    ]
    (ROOT / "docs/RUNS.md").write_text("\n\n".join(text) + "\n", encoding="utf8")
    print(
        len(rows),
        "verified runs",
        sum(r["seconds"] for r in rows),
        "seconds in recorded calls",
    )


if __name__ == "__main__":
    summary()
