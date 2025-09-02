#!/usr/bin/env python3
"""
Build cross-tabs using the developer-response proxy score.

Inputs:
  --in_csv  data/derived/annotation_with_proxy.csv
Outputs (to --out_dir):
  - ctab_proxy_bin_vs_sentiment.csv
  - ctab_proxy_bin_vs_secneg.csv
  - bank_proxy_vs_secneg.csv

Notes:
- Handles varied column names after merges (bank_x/bank_y, reviewId_x, etc.).
- If overall_sentiment is missing, derives it from star_rating (<=2 neg, >=4 pos).
- If developer_response_flag is missing, infers it from replyContent presence.
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/derived/annotation_with_proxy.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived/ctabs_proxy")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)

    # --- column fallbacks / normalization ---
    # bank column (handle bank_x/bank_y/app/app_key)
    bank_col = next((c for c in ["bank", "bank_x", "bank_y", "app", "app_key"] if c in df.columns), None)
    if bank_col is None:
        df["bank"] = "unknown"
        bank_col = "bank"

    # developer_response_flag (derive from replyContent if missing)
    if "developer_response_flag" not in df.columns:
        rc = df.get("replyContent", "")
        if not isinstance(rc, pd.Series):
            rc = pd.Series([""] * len(df))
        df["developer_response_flag"] = rc.astype(str).str.len().gt(0).astype(int)

    # proxy score column (fill from proxy_score if needed)
    if "proxy_score_filled" not in df.columns:
        ps = pd.to_numeric(df.get("proxy_score", 0), errors="coerce").fillna(0)
        df["proxy_score_filled"] = ps

    # reviewId (pick best available for counts)
    if "reviewId" not in df.columns:
        for c in ["review_id", "reviewId_x", "reviewId_y", "review_id_x", "review_id_y"]:
            if c in df.columns:
                df = df.rename(columns={c: "reviewId"})
                break
        if "reviewId" not in df.columns:
            df["reviewId"] = range(1, len(df) + 1)  # last-resort unique ids

    # overall_sentiment fallback
    if "overall_sentiment" not in df.columns:
        stars = pd.to_numeric(df.get("star_rating", df.get("score")), errors="coerce")
        df["overall_sentiment"] = np.where(stars <= 2, "neg", np.where(stars >= 4, "pos", "neu"))

    # security_negative_any fallback
    if "security_negative_any" not in df.columns:
        df["security_negative_any"] = 0

    # --- build bins for proxy score (0, 1, 2, 3+) ---
    df["proxy_bin"] = pd.cut(
        pd.to_numeric(df["proxy_score_filled"], errors="coerce").fillna(0),
        bins=[-0.1, 0, 1, 2, 10],
        labels=["0", "1", "2", "3+"]
    )

    # Only reviews that actually received a developer response
    sub = df[df["developer_response_flag"] == 1].copy()

    # 1) proxy_bin vs overall_sentiment
    ct1 = (
        sub.groupby(["proxy_bin", "overall_sentiment"], observed=True)
           .size()
           .reset_index(name="n")
    )
    # proportions within each proxy_bin
    ct1["pct_within_bin"] = ct1["n"] / ct1.groupby("proxy_bin", observed=True)["n"].transform("sum")
    ct1.to_csv(out_dir / "ctab_proxy_bin_vs_sentiment.csv", index=False)

    # 2) proxy_bin vs security_negative_any
    ct2 = (
        sub.groupby(["proxy_bin", "security_negative_any"], observed=True)
           .size()
           .reset_index(name="n")
    )
    ct2["pct_within_bin"] = ct2["n"] / ct2.groupby("proxy_bin", observed=True)["n"].transform("sum")
    ct2.to_csv(out_dir / "ctab_proxy_bin_vs_secneg.csv", index=False)

    # 3) bank-level: proxy_mean vs security-negative rate (responded set)
    bank = (
        sub.groupby(bank_col)
           .agg(
               proxy_mean=("proxy_score_filled", "mean"),
               secneg_rate=("security_negative_any", "mean"),
               n=("reviewId", "size"),
           )
           .reset_index()
           .rename(columns={bank_col: "bank"})
    )
    bank.to_csv(out_dir / "bank_proxy_vs_secneg.csv", index=False)

    print("Wrote cross-tabs to", out_dir)


if __name__ == "__main__":
    main()


"""
USAGE:
python src/step_7_c_proxy_crosstabs.py `
  --in_csv data/derived/annotation_with_proxy.csv `
  --out_dir data/derived/ctabs_proxy
"""