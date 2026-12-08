"""CIC-IDS2017 with time-respecting splits (revision: R1.4, R3.7, R4).

Cleaning, deduplication, conflict removal and per-class sampling are identical to
src/preprocess_cic.py; only the train/test split changes, and the model features are the
13 used in the main study. Rows keep their position within each day file, which follows the
flow-export (capture) order of CICFlowMeter.

  cic_temporal      within every day file, the earliest 70% of flows train, the latest 30% test
  cic_lodo_<day>    leave-one-day-out: one capture day is the test set, all other days train
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import preprocess_cic as P  # noqa: E402
from schema import CIC_SCHEMA as S  # noqa: E402

DAY_KEYS = {"Tuesday-WorkingHours": "tue", "Wednesday-workingHours": "wed",
            "Thursday-WorkingHours-Morning-WebAttacks": "thu_am",
            "Thursday-WorkingHours-Afternoon-Infilteration": "thu_pm",
            "Friday-WorkingHours-Morning": "fri_am", "Friday-WorkingHours-Afternoon-PortScan": "fri_portscan",
            "Friday-WorkingHours-Afternoon-DDos": "fri_ddos", "Monday-WorkingHours": "mon"}


def read_day(zf, name):
    with zf.open(name) as fh:
        n = sum(1 for _ in fh) - 1
    d = P.read_day(zf, name)          # keeps the original row index (finite rows only)
    d["row"] = d.index.to_numpy()
    d["pos"] = d["row"] / max(n - 1, 1)  # relative position within the day file
    return d.reset_index(drop=True)


def main():
    zf = zipfile.ZipFile(P.ZIP)
    df = pd.concat([read_day(zf, n) for n in sorted(zf.namelist()) if n.endswith(".csv")], ignore_index=True)
    df["label"] = (df.attack_cat != "BENIGN").astype(int)
    df = df.drop_duplicates(subset=S.features + ["attack_cat"])
    nlab = df.groupby(S.features)["label"].transform("nunique")
    df = df[nlab == 1]
    rng = np.random.default_rng(P.SEED)
    keep = []
    for cat, g in df.groupby("attack_cat"):
        k = len(g) if len(g) <= P.MIN_PER_CLASS else max(P.MIN_PER_CLASS, int(round(P.FRAC * len(g))))
        keep.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    df = pd.concat(keep).reset_index(drop=True)
    small = df.attack_cat.value_counts()
    df = df[~df.attack_cat.isin(small[small < 10].index)]
    df["day_key"] = df.day.map(DAY_KEYS)
    main_log = json.load(open(ROOT / "results/tables/cic_cleaning_log.json"))
    out = {}

    def save(key, tr, te, note):
        tr.to_csv(ROOT / f"data/processed/{key}_train.csv", index=False)
        te.to_csv(ROOT / f"data/processed/{key}_test.csv", index=False)
        log = {k: main_log[k] for k in ("model_features", "model_feature_roles", "role_counts")}
        log.update({"split": note, "clean_rows": {"train": len(tr), "test": len(te)},
                    "attack_share": {"train": round(tr.label.mean(), 4), "test": round(te.label.mean(), 4)},
                    "class_counts_train": tr.attack_cat.value_counts().to_dict(),
                    "class_counts_test": te.attack_cat.value_counts().to_dict()})
        json.dump(log, open(ROOT / f"results/tables/{key}_cleaning_log.json", "w"), indent=1, default=str)
        out[key] = {"train": len(tr), "test": len(te), "test_attacks": int(te.label.sum()),
                    "train_classes": sorted(tr.attack_cat.unique()), "test_classes": te.attack_cat.value_counts().to_dict()}

    is_tr = df.pos < 0.7
    save("cic_temporal", df[is_tr], df[~is_tr], "within each day file: earliest 70% of flows train, latest 30% test")
    for day, k in DAY_KEYS.items():
        if k == "mon":
            continue
        save(f"cic_lodo_{k}", df[df.day_key != k], df[df.day_key == k], f"leave-one-day-out: {day} held out")
    json.dump(out, open(ROOT / "results/tables/cic_temporal_splits.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
