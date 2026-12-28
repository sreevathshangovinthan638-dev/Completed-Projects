import numpy as np
import pandas as pd

from .image_quality import OUT, ROOT, SOURCES
from .metadata import BASE

MASTER = ROOT / "datasets/master_dataset.csv"
NUM = ["age", "diameter_1", "diameter_2"]
CAT = [
    "sex",
    "anatomical_site",
    "skin_type",
    "skin_cancer_history",
    "cancer_history",
    "itch",
    "grew",
    "hurt",
    "changed",
    "bleed",
    "elevation",
]
FIELDS = NUM + CAT
MAP = {
    "actinic keratosis": "ACK",
    "basal cell carcinoma": "BCC",
    "dermatofibroma": "DF",
    "melanoma": "MEL",
    "nevus": "NEV",
    "pigmented benign keratosis": "BKL",
    "seborrheic keratosis": "SEK",
    "squamous cell carcinoma": "SCC",
    "vascular lesion": "VASC",
}
BINARY = {
    "MEL": 1,
    "BCC": 1,
    "SCC": 1,
    "NEV": 0,
    "SEK": 0,
    "DF": 0,
    "BKL": 0,
    "benign": 0,
    "malignant": 1,
}


def validate(d):
    a = d[d.split != "excluded"]
    for k in ["patient_id", "lesion_id", "duplicate_group", "phash", "image_id"]:
        if a.groupby(k).split.nunique().max() > 1:
            raise ValueError("Leakage in " + k)
    assert not a.duplicate_group.duplicated().any()
    assert set(a.split) == {"train", "validation", "test"}
    assert a.groupby("phash").dataset_source.nunique().max() == 1
    assert a.standardized_diagnosis.notna().all()
    return a


def build():
    (ROOT / "results/visualizations").mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(OUT / "inventory.csv")
    parts = []
    for key, name in SOURCES.items():
        s = d[d.dataset_source == name].copy()
        m = pd.read_csv(ROOT / f"reports/{key}_manifest.csv")
        s = s.merge(
            m, left_on="image_path", right_on="path", how="left", validate="1:1"
        )
        ok = s.path.notna()
        assert (s.loc[ok, "duplicate_group"] == s.loc[ok, "digest"]).all()
        if key == "pad":
            meta = pd.read_csv(
                ROOT / "datasets/PAD_UFES_20/metadata.csv",
                dtype={"lesion_id": str, "elevation": str},
            )
            meta["image_id"] = meta.img_id.str.rsplit(".", n=1).str[0]
            meta = meta.rename(
                columns={
                    "gender": "sex",
                    "region": "anatomical_site",
                    "fitspatrick": "skin_type",
                }
            )
            s = s.merge(
                meta[["image_id", "patient_id", "lesion_id", "diagnostic"] + FIELDS],
                on="image_id",
                validate="1:1",
                how="left",
            )
            assert (s.diagnostic == s.label).all()
            s.loc[~s.eligible, "split"] = "excluded"
            s["metadata_source"] = "PAD"
        else:
            s["label"] = s.image_path.str.split("/").str[-2]
            if key == "isic":
                loc = BASE / "ISIC_2019"
                info = pd.read_csv(loc / "ISIC_2019_Training_Metadata.csv")
                gt = pd.read_csv(loc / "ISIC_2019_Training_GroundTruth.csv").set_index(
                    "image"
                )
                info["reference"] = info.image.map(
                    gt.idxmax(axis=1).replace({"AK": "ACK", "NV": "NEV"})
                )
                info = info.rename(
                    columns={
                        "image": "image_id",
                        "age_approx": "age",
                        "anatom_site_general": "anatomical_site",
                    }
                )
                info["metadata_source"] = "ISIC2019"
                ham = pd.read_csv(BASE / "HAM10000/archive.csv").rename(
                    columns={
                        "isic_id": "image_id",
                        "age_approx": "age",
                        "anatom_site_1": "anatomical_site",
                    }
                )
                ham["metadata_source"] = "HAM212"
                info = pd.concat(
                    [
                        info,
                        ham.loc[
                            ~ham.image_id.isin(info.image_id),
                            [
                                "image_id",
                                "age",
                                "sex",
                                "anatomical_site",
                                "lesion_id",
                                "metadata_source",
                            ],
                        ],
                    ]
                )
                s = s.merge(info, on="image_id", how="left", validate="m:1")
                mismatch = s.reference.notna() & s.reference.ne(
                    s.label.map(MAP).replace({"SEK": "BKL"})
                )
                print("ISIC label mismatches", mismatch.sum())
                s.loc[mismatch, "split"] = "excluded"
        s["original_diagnosis"] = s.label
        s["standardized_diagnosis"] = s.label.replace(MAP)
        parts.append(s)
    d = pd.concat(parts, ignore_index=True).drop(
        columns=["path", "label", "digest", "eligible"]
    )
    assert len(d) == len(pd.read_csv(OUT / "inventory.csv"))
    d[FIELDS] = d[FIELDS].replace(["UNK", "Unknown", "unknown", "NA", "N/A"], np.nan)
    d["metadata_available"] = d[FIELDS].notna().any(axis=1)
    d["missing_feature_mask"] = "m" + d[FIELDS].isna().astype(int).astype(str).agg(
        "".join, axis=1
    )
    d["clinical_history"] = (
        d[["skin_cancer_history", "cancer_history"]]
        .fillna("?")
        .astype(str)
        .agg("|".join, axis=1)
    )
    d["lesion_characteristics"] = (
        d[CAT[5:]].fillna("?").astype(str).agg("|".join, axis=1)
    )
    d["malignancy_label"] = d.standardized_diagnosis.map(BINARY)
    d["split"] = d.split.fillna("excluded")
    d.loc[d.quality == "Corrupt", "split"] = "excluded"
    # Remove all cross-source hash candidates. Keep the most protected split for related rows.
    d.loc[d.groupby("phash").dataset_source.transform("nunique") > 1, "split"] = (
        "excluded"
    )
    for k in ["phash", "patient_id", "lesion_id", "image_id"]:
        priority = d.split.map({"excluded": 0, "train": 1, "validation": 2, "test": 3})
        d.loc[priority < priority.groupby(d[k]).transform("max"), "split"] = "excluded"
    validate(d)
    d.to_csv(MASTER, index=False)
    print(pd.crosstab(d.dataset_source, d.split))
    print(pd.crosstab(d.dataset_source, d.metadata_source.fillna("unmatched")))
    print(
        pd.crosstab(
            d[d.split != "excluded"].standardized_diagnosis,
            d[d.split != "excluded"].split,
        )
    )
    return d


def eda(d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = d.copy()
    d["megapixels"] = ((d.width * d.height) / 1e6).round(1)
    d["age_band"] = pd.cut(d.age, [0, 20, 40, 60, 80, 120], include_lowest=True)
    d["repeat"] = d.duplicate_group.duplicated(False)
    for field in [
        "split",
        "standardized_diagnosis",
        "malignancy_label",
        "metadata_source",
        "metadata_available",
        "age_band",
        "sex",
        "anatomical_site",
        "megapixels",
        "quality",
        "repeat",
        "format",
        "image_quality_score",
    ]:
        t = pd.crosstab(d.dataset_source, d[field].astype("string").fillna("Unknown"))
        t.to_csv(OUT / (field + ".csv"))
        ax = t.T.plot.bar(
            figsize=(max(8, len(t.columns) * 0.33), 5),
            color=["#066b75", "#cd672d", "#51458a"],
            title=field.replace("_", " ").title() + " | raw inventory",
        )
        ax.set_ylabel("Images")
        plt.tight_layout()
        plt.savefig(ROOT / "results/visualizations" / f"{field}.png")
        plt.close()
    d[FIELDS].isna().groupby(d.dataset_source).mean().to_csv(OUT / "missing.csv")
    d.groupby("dataset_source")[
        ["blur", "contrast", "brightness", "width", "height"]
    ].describe().to_csv(OUT / "quality_stats.csv")
    pd.crosstab([d.dataset_source, d.standardized_diagnosis], d.split).to_csv(
        OUT / "support.csv"
    )
