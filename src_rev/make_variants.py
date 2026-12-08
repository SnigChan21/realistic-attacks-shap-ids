"""Feature-set variants of the processed datasets (revision: R3.11, R3.12).

  <ds>_nocorr        no correlation filter: every schema feature is a model feature
  <ds>_drop_<feat>   one high-importance feature removed (top-3 by clean mean |SHAP|, after
                     source TTL, which the submitted paper already ablated)
Processed rows are unchanged (symlinks); only the model-feature list differs.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DROP = {"unsw": ["ct_srv_dst", "dttl", "dmean"], "cic": ["dst_port", "bwd_bytes", "init_win_bwd"]}


def variant(ds, key, feats, note):
    for part in ("train", "test"):
        dst = ROOT / f"data/processed/{key}_{part}.csv"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(ROOT / f"data/processed/{ds}_{part}.csv", dst)
    log = json.load(open(ROOT / f"results/tables/{ds}_cleaning_log.json"))
    log["model_features"] = feats
    log["variant"] = note
    json.dump(log, open(ROOT / f"results/tables/{key}_cleaning_log.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from schema import CIC_SCHEMA, UNSW_SCHEMA
    for ds, sch in (("unsw", UNSW_SCHEMA), ("cic", CIC_SCHEMA)):
        base = json.load(open(ROOT / f"results/tables/{ds}_cleaning_log.json"))["model_features"]
        variant(ds, f"{ds}_nocorr", list(sch.features), "no correlation filter")
        for f in DROP[ds]:
            variant(ds, f"{ds}_drop_{f}", [x for x in base if x != f], f"feature {f} removed")
    print("ok")
