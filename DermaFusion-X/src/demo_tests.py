"""Local replay only. Run python -m src.demo_tests from project root."""

from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
from contextlib import redirect_stdout
import io
import sklearn
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pypdf import PdfReader
from .final_demo import (
    PAD,
    ISIC,
    BINARY,
    OfflineDemo,
    FIELDS,
    ROOT,
    RESULTS,
    cohort,
    dashboard,
)


def heldout(run):
    return (
        cohort(run.split("_")[0], "full").query("split=='test'").reset_index(drop=True)
    )


def example(d):
    return d[(d.quality == "Acceptable") & d[FIELDS].notna().all(axis=1)].iloc[0]


def run_tests():
    torch.set_num_threads(3)
    rows = []
    tests = {}

    def check(name, ok):
        tests[name] = "PASS" if ok else "FAIL"
        print(name, tests[name], flush=True)

    def record(name, r, row=None):
        item = {
            "case": name,
            "reference": None if row is None else row.standardized_diagnosis,
        }
        for key in [
            "run",
            "status",
            "error",
            "quality",
            "available",
            "top",
            "probability",
            "risk",
            "temperature",
            "entropy",
            "entropy_limit",
            "variance",
            "unsupported",
            "recommendation",
        ]:
            item[key] = r.get(key)
        item["reasons"] = " / ".join(r.get("reasons", []))
        if r.get("pdf"):
            item["report"] = str(r["pdf"].relative_to(ROOT))
        rows.append(item)
        if row is not None and name in ["Matched PAD", "ISIC", "Binary"]:
            with np.load(RESULTS / "final_analysis/scores" / (r["run"] + ".npz")) as s:
                pred = np.array([r["probabilities"][k] for k in s["names"]])
                check(
                    name + " score replay",
                    len(s["y"]) > row.name
                    and s["names"][s["y"][row.name]] == row.standardized_diagnosis
                    and np.allclose(pred, s["p"][row.name], atol=1e-4),
                )

    d = heldout(PAD)
    a = example(d)
    fields = a[FIELDS].to_dict()
    b = d[d.quality == "Poor"].iloc[0]
    ent = np.load(RESULTS / "metrics" / PAD / "uncertainty.npz")["entropy"]
    c = d.loc[pd.Series(ent, index=d.index)[d.quality == "Acceptable"].idxmax()]
    with (
        patch("socket.socket.connect", side_effect=RuntimeError("Offline")) as socket,
        patch(
            "torch.hub.download_url_to_file", side_effect=RuntimeError("No downloads")
        ) as dl,
        patch("src.final_demo.cohort", side_effect=RuntimeError("No cohort access")),
    ):
        demo = OfflineDemo()
        r = demo.one(a.image_path, fields)
        record("Matched PAD", r, a)
        check(
            "Single image with matched data",
            r["available"] == len(FIELDS)
            and len(r["probabilities"]) == 6
            and r["risk"] is None,
        )
        check(
            "Confidence and MC dropout",
            abs(sum(r["probabilities"].values()) - 1) < 1e-5
            and r["entropy"] > 0
            and r["variance"] > 0,
        )
        check(
            "Heatmap rendering",
            all(
                r["visuals"][k].shape == (224, 224, 3)
                and not np.array_equal(r["visuals"][k], r["visuals"]["Input"])
                for k in ["Grad-CAM", "Grad-CAM++"]
            ),
        )
        for name, meta, n in [
            (
                "Partial PAD",
                {k: fields[k] for k in ["age", "sex", "anatomical_site"]},
                3,
            ),
            ("No metadata", None, 0),
        ]:
            out = demo.one(a.image_path, meta)
            record(name, out, a)
            check(name, out["available"] == n and np.isfinite(out["probability"]))
        u = demo.one(c.image_path, c[FIELDS].to_dict())
        record("High entropy", u, c)
        check(
            "Uncertainty referral",
            "High uncertainty" in u["reasons"]
            and u["abstain"]
            and "refer" in u["recommendation"],
        )
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / ("broken" + Path(a.image_path).suffix)
            bad.write_bytes((ROOT / a.image_path).read_bytes()[:18])
            bmp = Path(tmp) / "real.bmp"
            with Image.open(ROOT / a.image_path) as im:
                im.convert("RGB").save(bmp)
            wrong = Path(tmp) / "wrong.jpg"
            wrong.write_bytes(bmp.read_bytes())
            batch = demo.batch(
                [a.image_path, bad, bmp, wrong, b.image_path],
                [fields, None, None, None, None],
            )
            for name, out, row in zip(
                ["Batch start", "Truncated", "BMP", "Disguised BMP", "Low quality"],
                batch,
                [a, None, None, None, b],
            ):
                record(name, out, row)
            for out, why in zip(batch[1:4], ["Corrupted", "Unsupported", "File type"]):
                check(
                    why + " rejection",
                    out["status"] == "rejected"
                    and out["error"].startswith(why)
                    and not out["pdf"],
                )
            check(
                "Mixed batch and ordering",
                len(batch) == 5
                and batch[0]["probabilities"] == r["probabilities"]
                and batch[-1].get("available") == 0,
            )
            check(
                "Low quality referral",
                batch[-1]["abstain"] and "Poor quality" in batch[-1]["reasons"],
            )
            try:
                demo.batch([a.image_path, b.image_path], [fields])
            except ValueError:
                check("Metadata alignment guard", True)
            else:
                check("Metadata alignment guard", False)
        for photo in ["china", "flower"]:
            out = demo.one(
                Path(sklearn.__file__).parent / "datasets/images" / (photo + ".jpg"),
                save_pdf=False,
            )
            record(photo, out)
            check("OOD flag on " + photo, out["unsupported"] and out["abstain"])
        for name, run in [("ISIC", ISIC), ("Binary", BINARY)]:
            sub = heldout(run)
            if run == BINARY:
                sub = sub[sub.dataset_source == "PAD_UFES_20"]
            row = sub[sub.quality == "Acceptable"].iloc[0]
            model = OfflineDemo(run)
            out = model.one(row.image_path)
            record(name, out, row)
            if run == BINARY:
                check(
                    "Binary temperature scaling",
                    out["temperature"] == model.metrics["temperature"]
                    and out["risk"] == out["probabilities"]["malignant"],
                )
            else:
                check(
                    "ISIC label space",
                    len(out["probabilities"]) == 8 and out["risk"] is None,
                )
        log = io.StringIO()
        with redirect_stdout(log):
            selector, files, records, go = dashboard()
            files.value = str(a.image_path)
            go.click()
        check("Notebook button", "Private report:" in log.getvalue())
        check("Offline inference", not socket.called and not dl.called)
    pdfs = [item["report"] for item in rows if "report" in item]
    check(
        "Individual PDF reports",
        len(set(pdfs)) == 8
        and all(
            "No clinical validation" in PdfReader(ROOT / p).pages[0].extract_text()
            for p in pdfs
        ),
    )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "DEMO_RESULTS.csv", index=False)
    pd.Series(tests, name="status").to_csv(
        RESULTS / "demo_checks.csv", index_label="check"
    )
    from .demo_summary import render

    render(df, tests)


if __name__ == "__main__":
    run_tests()
