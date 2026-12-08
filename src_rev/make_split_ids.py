"""Write stable flow identifiers for every split, plus SHA-256 checksums of the processed files.

UNSW-NB15: (partition, row) = row number (0-based, header excluded) in the official CSV.
CIC-IDS2017: (day, row) = day file stem and row number (0-based, header excluded) in MachineLearningCSV.

The script re-runs the cleaning with an identifier column attached and checks that the resulting
feature matrices are identical to data/processed/*.csv, so the identifiers define the splits exactly.
Output: data/splits/*.csv.gz and data/splits/SHA256SUMS.txt
"""
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src_rev"))
import preprocess_unsw as PU  # noqa: E402
import preprocess_cic as PC  # noqa: E402
import preprocess_cic_temporal as PT  # noqa: E402
from schema import UNSW_SCHEMA, CIC_SCHEMA  # noqa: E402

OUT = ROOT / "data/splits"
OUT.mkdir(parents=True, exist_ok=True)


def check(ids_df, key, feats):
    ref = pd.read_csv(ROOT / f"data/processed/{key}.csv")
    a, b = ids_df[feats].to_numpy(float), ref[feats].to_numpy(float)
    ok = a.shape == b.shape and np.allclose(a, b, rtol=1e-9, atol=1e-9)
    print(f"{key}: {len(ids_df)} rows, identical to processed file: {ok}")
    assert ok, key


def unsw():
    F = UNSW_SCHEMA.features
    parts = {}
    for part in ("training", "testing"):
        raw = pd.read_csv(PU.RAW / f"UNSW_NB15_{part}-set.csv")
        d = PU.to_frame(raw)
        d["partition"], d["row"] = part, np.arange(len(d))
        d = d[np.isfinite(d[F].to_numpy()).all(axis=1)]
        parts[part] = d
    key = F + ["label"]
    tr = parts["training"].drop_duplicates(subset=key)
    te = parts["testing"].drop_duplicates(subset=key)
    seen = pd.MultiIndex.from_frame(tr[key].round(9))
    te = te[~pd.MultiIndex.from_frame(te[key].round(9)).isin(seen)]
    check(tr, "unsw_train", F)
    check(te, "unsw_test", F)
    for name, d in (("unsw_train", tr), ("unsw_test", te)):
        d[["partition", "row"]].to_csv(OUT / f"{name}_ids.csv.gz", index=False)


def cic():
    F = CIC_SCHEMA.features
    zf = zipfile.ZipFile(PC.ZIP)
    df = pd.concat([PT.read_day(zf, n) for n in sorted(zf.namelist()) if n.endswith(".csv")], ignore_index=True)
    df["label"] = (df.attack_cat != "BENIGN").astype(int)
    df = df.drop_duplicates(subset=F + ["attack_cat"])
    nlab = df.groupby(F)["label"].transform("nunique")
    df = df[nlab == 1]
    rng = np.random.default_rng(PC.SEED)
    keep = []
    for cat, g in df.groupby("attack_cat"):
        k = len(g) if len(g) <= PC.MIN_PER_CLASS else max(PC.MIN_PER_CLASS, int(round(PC.FRAC * len(g))))
        keep.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    df = pd.concat(keep).reset_index(drop=True)
    small = df.attack_cat.value_counts()
    df = df[~df.attack_cat.isin(small[small < 10].index)]
    df["day_key"] = df.day.map(PT.DAY_KEYS)
    tr, te = train_test_split(df, test_size=0.3, stratify=df.attack_cat, random_state=PC.SEED)
    splits = {"cic_train": tr, "cic_test": te,
              "cic_temporal_train": df[df.pos < 0.7], "cic_temporal_test": df[df.pos >= 0.7]}
    for k in PT.DAY_KEYS.values():
        if k != "mon":
            splits[f"cic_lodo_{k}_train"] = df[df.day_key != k]
            splits[f"cic_lodo_{k}_test"] = df[df.day_key == k]
    for name, d in splits.items():
        check(d, name, F)
        d[["day", "row", "attack_cat"]].to_csv(OUT / f"{name}_ids.csv.gz", index=False)


def checksums():
    lines = []
    for f in sorted((ROOT / "data/processed").glob("*.csv")) + sorted(OUT.glob("*.csv.gz")):
        if f.is_symlink():
            continue
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        lines.append(f"{h}  {f.relative_to(ROOT)}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "checksums")


if __name__ == "__main__":
    unsw()
    cic()
    checksums()
