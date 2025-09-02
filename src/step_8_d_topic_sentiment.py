# src2/step_8c_topic_sentiment.py
#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign_csv", required=True, help="data/derived/review_topic_assignments.csv")
    ap.add_argument("--ann_csv",    required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--out_dir",    required=True, help="data/derived")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    assign = pd.read_csv(args.assign_csv)
    ann    = pd.read_csv(args.ann_csv)

    # sentiment
    if "overall_sentiment" not in ann.columns:
        stars = pd.to_numeric(ann.get("star_rating", ann.get("score")), errors="coerce")
        ann["overall_sentiment"] = np.where(stars<=2,"neg", np.where(stars>=4,"pos","neu"))

    merged = assign.merge(ann[["reviewId","bank","overall_sentiment"]], on="reviewId", how="left")

    # topic vs sentiment
    t1 = (merged.groupby(["topic","overall_sentiment"]).size()
                .reset_index(name="n"))
    t1["pct_within_topic"] = t1["n"] / t1.groupby("topic")["n"].transform("sum")
    t1.to_csv(Path(args.out_dir,"topic_vs_sentiment.csv"), index=False)

    # bank x topic vs sentiment (optional pivot for plots)
    t2 = (merged.groupby(["bank","topic","overall_sentiment"]).size()
                .reset_index(name="n"))
    t2["pct_within_bank_topic"] = t2["n"] / t2.groupby(["bank","topic"])["n"].transform("sum")
    t2.to_csv(Path(args.out_dir,"bank_topic_vs_sentiment.csv"), index=False)

    print("Wrote topic_vs_sentiment.csv and bank_topic_vs_sentiment.csv")

if __name__ == "__main__":
    main()
