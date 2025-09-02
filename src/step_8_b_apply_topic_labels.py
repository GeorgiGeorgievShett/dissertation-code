# src2/step_8a_apply_topic_labels.py
#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True, help="data/derived/topic_labels.csv")
    ap.add_argument("--assign_csv", required=True, help="data/derived/review_topic_assignments.csv")
    ap.add_argument("--prev_csv",   required=True, help="data/derived/topic_prevalence_by_bank.csv")
    ap.add_argument("--out_dir",    required=True, help="data/derived")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    lab  = pd.read_csv(args.labels_csv)
    assign = pd.read_csv(args.assign_csv)
    prev   = pd.read_csv(args.prev_csv)

    assign_l = assign.merge(lab, on="topic", how="left")
    prev_l   = prev.merge(lab, on="topic", how="left")

    assign_l.to_csv(Path(args.out_dir,"review_topic_assignments_labeled.csv"), index=False)
    prev_l.to_csv(Path(args.out_dir,"topic_prevalence_by_bank_labeled.csv"), index=False)
    print("Wrote labeled files into", args.out_dir)

if __name__ == "__main__":
    main()
