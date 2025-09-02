#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.in_csv)

    # Ensure required columns exist
    if "bank" not in df.columns:
        raise SystemExit("Column 'bank' not found in input.")
    if "star_rating" not in df.columns:
        if "score" in df.columns:
            df["star_rating"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
        else:
            raise SystemExit("Need 'star_rating' or 'score' in input.")

    # Overall sentiment from stars if not present
    if "overall_sentiment" not in df.columns:
        df["overall_sentiment"] = df["star_rating"].apply(lambda s: "neg" if s<=2 else ("pos" if s>=4 else "neu"))

    # Make sure aspect columns exist and are boolean/int (so means work as rates)
    for a in ASPECTS:
        col = f"aspect_{a}"
        if col not in df.columns:
            df[col] = False
        df[col] = df[col].astype(bool).astype(int)

    # ------------------------------
    # Bank vs sentiment (row-wise pct within bank)
    # ------------------------------
    bank_sent = (
        df.groupby(["bank","overall_sentiment"])
          .size()
          .reset_index(name="n")
          .sort_values(["bank","overall_sentiment"])
          .reset_index(drop=True)
    )
    # Use transform to align the index
    bank_sent["pct"] = bank_sent.groupby("bank")["n"].transform(lambda x: x / x.sum())
    bank_sent.to_csv(out_dir / "ctab_bank_vs_sent.csv", index=False)

    # ------------------------------
    # Aspect presence vs sentiment (conditional on aspect=1)
    # ------------------------------
    for a in ASPECTS:
        col = f"aspect_{a}"
        sub = df[df[col] == 1].copy()
        if sub.empty:
            continue

        tab = (
            sub.groupby(["overall_sentiment"])
               .size()
               .reset_index(name="n")
               .sort_values("overall_sentiment")
               .reset_index(drop=True)
        )
        total = tab["n"].sum()
        tab[col] = 1  # keep the aspect column for clarity in the output
        tab["pct"] = tab["n"] / max(total, 1)
        tab.to_csv(out_dir / f"ctab_aspect_vs_sent_{a}.csv", index=False)

    # ------------------------------
    # Aspect coverage by bank (share of reviews mentioning each aspect)
    # ------------------------------
    asp_cols = [f"aspect_{a}" for a in ASPECTS]
    asp_bank = (
        df.groupby("bank")[asp_cols]
          .mean()  # mean of 0/1 = prevalence
          .reset_index()
    )
    asp_bank.to_csv(out_dir / "aspect_distribution_by_bank.csv", index=False)

    print("Wrote cross-tabs to", out_dir)

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_5_a_cross_tabs.py `
  --in_csv data/clean/annotation_auto.csv `
  --out_dir data/derived
"""