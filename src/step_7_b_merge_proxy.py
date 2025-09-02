#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def to_dt(s):
    return pd.to_datetime(s, errors="coerce", utc=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_csv", required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--dev_csv", required=True, help="data/derived/dev_response_scored.csv")
    ap.add_argument("--out_csv", required=True, help="data/derived/annotation_with_proxy.csv")
    args = ap.parse_args()

    ann = pd.read_csv(args.ann_csv)
    dev = pd.read_csv(args.dev_csv)

    # --- Recompute & clean response lag ---
    if {"at","repliedAt"}.issubset(dev.columns):
        t_review = to_dt(dev["at"])
        t_reply  = to_dt(dev["repliedAt"])
        lag_days = (t_reply - t_review).dt.total_seconds() / (60*60*24)
        # drop clearly bad values
        dev["dev_response_lag_days"] = lag_days.mask((lag_days < 0) | (lag_days > 120))

    # Mark every dev row as "has response" (dev file contains only responded reviews)
    dev["has_dev_response"] = 1

    # --- Keep ONLY merge keys & proxy fields from dev (drop dev.bank to avoid bank_x/bank_y) ---
    keep_cols = [
        "reviewId",
        "proxy_score","flag_apology","flag_explain","flag_action","flag_education","flag_empathy",
        "dev_response_lag_days","has_dev_response"
    ]
    for c in keep_cols:
        if c not in dev.columns:
            dev[c] = np.nan
    devm = dev[keep_cols].drop_duplicates("reviewId")

    # --- Merge: left join keeps all annotated reviews; bank comes from ann only ---
    out = ann.merge(devm, on="reviewId", how="left")

    # If for any reason earlier runs left bank_x/bank_y, coalesce back to a single 'bank'
    if "bank" not in out.columns:
        bx = out["bank_x"] if "bank_x" in out.columns else None
        by = out["bank_y"] if "bank_y" in out.columns else None
        if bx is not None or by is not None:
            out["bank"] = bx.where(bx.notna(), by) if bx is not None else by
        # drop suffixes if present
        for c in ["bank_x","bank_y"]:
            if c in out.columns:
                out = out.drop(columns=c)

    # --- Flags / types ---
    # developer_response_flag = 1 when we had any dev row
    out["developer_response_flag"] = out["has_dev_response"].fillna(0).astype(int)

    # proxy score filled (0..5)
    if "proxy_score" in out.columns:
        out["proxy_score_filled"] = pd.to_numeric(out["proxy_score"], errors="coerce").fillna(0).clip(0, 5).astype(int)
    else:
        out["proxy_score_filled"] = 0

    # ensure star_rating numeric (handy later)
    if "star_rating" in out.columns:
        out["star_rating"] = pd.to_numeric(out["star_rating"], errors="coerce")

    # drop helper
    if "has_dev_response" in out.columns:
        out = out.drop(columns=["has_dev_response"])

    # --- Write ---
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8")

    responded = int(out["developer_response_flag"].sum()) if "developer_response_flag" in out.columns else 0
    print(f"Wrote merged file → {args.out_csv}")
    print(f"Rows with a developer response: {responded}")
    if "bank" in out.columns:
        print("OK: Single 'bank' column present.")

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_7_b_merge_proxy.py `
  --ann_csv data/clean/annotation_auto.csv `
  --dev_csv data/derived/dev_response_scored.csv `
  --out_csv data/derived/annotation_with_proxy.csv
"""