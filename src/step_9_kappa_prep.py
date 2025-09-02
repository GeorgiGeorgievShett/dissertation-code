#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/derived/reviews_security_prefilter.csv OR data/clean/reviews_clean.csv")
    ap.add_argument("--out_dir", required=True, help="data/clean")
    ap.add_argument("--n_total", type=int, default=400, help="target reviews for κ workset")
    ap.add_argument("--stratify_on", choices=["bank","none"], default="bank")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    # pick best text col
    if "text_norm" in df.columns and df["text_norm"].notna().any():
        df["review_text"] = df["text_norm"].fillna("").astype(str)
    elif "review_text" in df.columns:
        df["review_text"] = df["review_text"].fillna("").astype(str)
    elif "content" in df.columns:
        df["review_text"] = df["content"].fillna("").astype(str)
    else:
        raise SystemExit("No review text column (text_norm/review_text/content)")

    # OPTIONAL: restrict to security candidates if column exists
    base = df[df.get("security_candidate", True) == True].copy()
    if base.empty:
        base = df.copy()

    # Drop anything that could bias raters
    drop_cols = [c for c in base.columns if c.lower().startswith(("auto_", "pol_", "aspect_", "star", "score"))]
    keep_cols = ["reviewId","bank","review_text"]
    base = base.drop(columns=drop_cols, errors="ignore")[keep_cols]

    # Stratify
    if args.stratify_on == "bank" and "bank" in base.columns:
        k = max(1, args.n_total // base["bank"].nunique())
        parts = []
        for b, grp in base.groupby("bank"):
            parts.append(grp.sample(n=min(k, len(grp)), random_state=42))
        work = pd.concat(parts, ignore_index=True).drop_duplicates("reviewId")
        # top-up if under target
        if len(work) < args.n_total:
            need = args.n_total - len(work)
            pool = base[~base["reviewId"].isin(work["reviewId"])]
            take = min(need, len(pool))
            if take > 0:
                work = pd.concat([work, pool.sample(n=take, random_state=43)], ignore_index=True)
    else:
        work = base.sample(n=min(args.n_total, len(base)), random_state=42)

    # Add empty annotation columns
    for a in ASPECTS:
        work[f"aspect_{a}"] = ""       # 1/0 for presence
        work[f"pol_{a}"] = ""          # neg/neu/pos (only if presence=1)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    r1 = out_dir / "annotation_rater1.csv"
    r2 = out_dir / "annotation_rater2.csv"
    work.to_csv(r1, index=False, encoding="utf-8")
    work.to_csv(r2, index=False, encoding="utf-8")
    print(f"Wrote {len(work)} rows → {r1} and {r2}")
    print("Annotate: aspect_* as 1/0; pol_* as neg/neu/pos (only when aspect_* == 1).")

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_9_kappa_prep.py `
  --in_csv data/derived/reviews_security_prefilter.csv `
  --out_dir data/clean `
  --n_total 400 `
  --stratify_on bank
"""

"""
IMPORTANT NOTE:
The .csv created from this script need to be manually analyzed and filled
for each category (aspect_) if the review fits the criteria must be filled with "1"
and for each category (pol_) of that category must be filled with neg/pos/neu depending on the feelings.
You need both files to run a kappa calculation (preferably two different rators.)
"""