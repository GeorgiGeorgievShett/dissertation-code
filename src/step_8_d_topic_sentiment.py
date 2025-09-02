#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df

def find_review_id(cols):
    for c in ("reviewId", "reviewID", "review_id", "id"):
        if c in cols: return c
    raise ValueError("Could not find a review ID column (tried: reviewId, reviewID, review_id, id).")

def main():
    ap = argparse.ArgumentParser(
        description="Topic × sentiment (and Bank × Topic × Sentiment) from assignments + annotated reviews."
    )
    ap.add_argument("--assign_csv", required=True, help="e.g., data/derived/review_topic_assignments.csv")
    ap.add_argument("--ann_csv",    required=True, help="e.g., data/derived/reviews_security_prefilter.csv")
    ap.add_argument("--out_dir",    required=True, help="e.g., data/derived")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    assign = norm_cols(pd.read_csv(args.assign_csv))
    ann    = norm_cols(pd.read_csv(args.ann_csv))

    # Identify ID column name in each (handles reviewId/review_id/etc.)
    assign_id = find_review_id(assign.columns)
    ann_id    = find_review_id(ann.columns)

    # Build/derive overall_sentiment if missing (from star_rating or score)
    if "overall_sentiment" not in ann.columns:
        stars = pd.to_numeric(ann.get("star_rating", ann.get("score")), errors="coerce")
        ann["overall_sentiment"] = np.where(stars <= 2, "neg",
                                            np.where(stars >= 4, "pos", "neu"))

    # Merge: bring only what we need from ann; include bank if ann has it
    ann_cols = [ann_id, "overall_sentiment"]
    if "bank" in ann.columns:
        ann_cols.append("bank")
    merged = assign.merge(ann[ann_cols], left_on=assign_id, right_on=ann_id, how="left", suffixes=("", "_ann"))

    # Coalesce bank into a single column robustly (bank, bank_x, bank_y, bank_ann, or any column containing 'bank')
    bank_cols = [c for c in merged.columns if "bank" in c.lower()]
    if bank_cols:
        merged["bank"] = merged[bank_cols].bfill(axis=1).iloc[:, 0]
        # Drop helper bank columns except the final 'bank'
        for c in bank_cols:
            if c != "bank":
                merged.drop(columns=c, inplace=True, errors="ignore")
    else:
        # No bank anywhere; still proceed so topic-by-sentiment is produced
        merged["bank"] = ""

    # Sanity: ensure required columns exist
    if "topic" not in merged.columns:
        raise ValueError("No 'topic' column found in assignments CSV after merge.")
    if "overall_sentiment" not in merged.columns:
        raise ValueError("No 'overall_sentiment' could be built or found in annotation CSV.")

    # Topic vs sentiment
    t1 = (merged.groupby(["topic", "overall_sentiment"])
                 .size()
                 .reset_index(name="n"))
    t1["pct_within_topic"] = t1["n"] / t1.groupby("topic")["n"].transform("sum")
    t1.to_csv(out_dir / "topic_vs_sentiment.csv", index=False)

    # Bank × Topic vs sentiment
    t2 = (merged.groupby(["bank", "topic", "overall_sentiment"])
                 .size()
                 .reset_index(name="n"))
    t2["pct_within_bank_topic"] = t2["n"] / t2.groupby(["bank", "topic"])["n"].transform("sum")
    t2.to_csv(out_dir / "bank_topic_vs_sentiment.csv", index=False)

    print("Wrote", (out_dir / "topic_vs_sentiment.csv").resolve())
    print("Wrote", (out_dir / "bank_topic_vs_sentiment.csv").resolve())

if __name__ == "__main__":
    main()

"""
USAGE:
python src\step_8_d_topic_sentiment.py `
  --assign_csv data\derived\review_topic_assignments_labeled.csv `
  --ann_csv    data\derived\reviews_security_prefilter.csv `
  --out_dir    data\derived
"""