"""Replay the separate full PAD ViT follow-up from trusted local files."""

import json
import hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from .train import ROOT, MASTER, cohort, restore, tensors, take
from .reliability import paired_accuracy


def compare():
    d = cohort("pad", "full")
    test = d[d.split == "test"]
    assert len(test) == 340 and test.patient_id.nunique() == 206
    assert not set(test.patient_id).intersection(d[d.split != "test"].patient_id)
    version = hashlib.sha256(MASTER.read_bytes()).hexdigest()
    rows = []
    preds = {}
    for name in (
        "pad_vit_image_full_42",
        "pad_efficientnet_image_full_42",
        "pad_efficientnet_quality_full_42",
        "pad_efficientnet_quality_full_43",
    ):
        folder = ROOT / "models/checkpoints" / name
        results = ROOT / "results/metrics" / name
        info = json.loads((folder / "run.json").read_text())
        assert info["version"] == version and info["status"] == "trained"
        m, prep, state = restore(folder)
        inputs, _ = tensors(d, info["config"], prep)
        with torch.no_grad():
            pred = m(*take(inputs, test.index.to_numpy())).argmax(1).numpy()
        labels = np.asarray(state["names"])
        truth = test.standardized_diagnosis.to_numpy()
        preds[name] = labels[pred]
        cm = confusion_matrix(truth, preds[name], labels=labels)
        np.testing.assert_array_equal(
            cm, pd.read_csv(results / "confusion.csv", index_col=0).values
        )
        s = json.loads((results / "metrics.json").read_text())
        assert np.isclose(s["macro_f1"], f1_score(truth, preds[name], average="macro"))
        assert np.isclose(s["accuracy"], cm.trace() / cm.sum())
        rows.append(
            {
                k: s[k]
                for k in (
                    "run",
                    "n",
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "auroc_macro",
                    "auprc_macro",
                    "ece",
                    "brier",
                )
            }
        )
    paired = paired_accuracy(
        truth,
        preds["pad_vit_image_full_42"],
        preds["pad_efficientnet_image_full_42"],
        test.patient_id.to_numpy(),
    )
    return {"rows": rows, "vit_minus_efficientnet_image": paired}


if __name__ == "__main__":
    data = compare()
    (ROOT / "results/VIT_FOLLOWUP.json").write_text(json.dumps(data, indent=2))
    print(data["vit_minus_efficientnet_image"])
