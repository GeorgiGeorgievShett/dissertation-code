#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto_csv", required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--silver_csv", required=True, help="data/derived/kappa/annotation_silver.csv")
    ap.add_argument("--out_csv", required=True, help="data/clean/annotation_manual_silver_merged.csv")
    args = ap.parse_args()

    auto = pd.read_csv(args.auto_csv)
    sil  = pd.read_csv(args.silver_csv)

    # keep only silver columns we need
    keep = ["reviewId"] + [f"aspect_{a}" for a in ASPECTS] + [f"pol_{a}" for a in ASPECTS]
    for c in keep:
        if c not in sil.columns:
            sil[c] = np.nan
    sil = sil[keep]

    # drop auto aspect/pol, then merge silver values
    drop_cols = [c for c in auto.columns if c.startswith("aspect_") or c.startswith("pol_")]
    auto = auto.drop(columns=drop_cols, errors="ignore")

    out = auto.merge(sil, on="reviewId", how="left")
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Wrote merged analysis file → {args.out_csv}")

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_13_b_kappa_silver_into_auto.py `
  --auto_csv data/clean/annotation_auto.csv `
  --silver_csv data/derived/kappa/annotation_silver.csv `
  --out_csv data/clean/annotation_manual_silver_merged.csv

  ALSO U CAN APPLY:
# cross-tabs
python src/step_5_cross_tabs.py `
  --in_csv data/clean/annotation_manual_silver_merged.csv `
  --out_dir data/derived
s
# quick models
python src/step_5_d_quick_models.py `
  --in_csv data/clean/annotation_manual_silver_merged.csv `
  --out_dir data/derived/models
"""