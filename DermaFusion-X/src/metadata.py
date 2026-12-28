import hashlib
import io
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[1] / "datasets/additional_metadata"


def download():
    for name in ["HAM10000", "ISIC_2019", "SIIM_ISIC_2020"]:
        (BASE / name).mkdir(exist_ok=True, parents=True)
    for year, kind in [
        (2019, "Training_Metadata"),
        (2019, "Training_GroundTruth"),
        (2019, "Test_Metadata"),
        (2020, "Training_GroundTruth_v2"),
        (2020, "Test_Metadata"),
    ]:
        file = f"ISIC_{year}_{kind}.csv"
        path = BASE / ("ISIC_2019" if year == 2019 else "SIIM_ISIC_2020") / file
        url = f"https://isic-archive.s3.amazonaws.com/challenges/{year}/{file}"
        try:
            r = requests.get(url, timeout=40)
            r.raise_for_status()
            data = pd.read_csv(io.BytesIO(r.content))
            assert (
                len(data) > 1000
                and data.iloc[:, 0].is_unique
                and str(data.iloc[0, 0]).startswith("ISIC_")
            )
            print(
                file,
                len(data),
                data.columns.tolist(),
                hashlib.sha256(r.content).hexdigest(),
            )
            path.write_bytes(r.content)
        except Exception as e:
            print(file, e)
    try:
        r = requests.get(
            "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/DBW86T",
            timeout=20,
        )
        r.raise_for_status()
        f = next(
            f["dataFile"]
            for f in r.json()["data"]["latestVersion"]["files"]
            if "HAM10000_metadata" in f["label"]
        )
        r = requests.get(
            "https://dataverse.harvard.edu/api/access/datafile/"
            + str(f["id"])
            + "?format=original",
            timeout=30,
        )
        r.raise_for_status()
        ham = pd.read_csv(io.BytesIO(r.content))
        assert len(ham) == 10015 and ham.image_id.is_unique
        (BASE / "HAM10000/HAM10000_metadata.csv").write_bytes(r.content)
    except Exception as e:
        print("HAM10000", e)


def archive():
    r = requests.get(
        "https://api.isic-archive.com/collections/212/metadata/", timeout=60
    )
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    assert df.isic_id.is_unique and len(df) >= 10015
    (BASE / "HAM10000/archive.csv").write_bytes(r.content)
    print("Expanded HAM archive", len(df), hashlib.sha256(r.content).hexdigest())


if __name__ == "__main__":
    download()
    archive()
