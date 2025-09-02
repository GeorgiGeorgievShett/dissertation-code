#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
from scipy.stats import chi2_contingency

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

def wilson_ci(k, n, alpha=0.05):
    low, high = proportion_confint(k, n, alpha=alpha, method="wilson")
    return float(low), float(high)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived/ctabs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.in_csv)

    # --- required columns / fallbacks ---
    if "bank" not in df.columns:
        raise SystemExit("Column 'bank' not found in input.")
    # stars -> overall sentiment
    if "overall_sentiment" not in df.columns:
        star_src = "star_rating" if "star_rating" in df.columns else ("score" if "score" in df.columns else None)
        if star_src is None:
            raise SystemExit("Need 'overall_sentiment' or a star column ('star_rating' or 'score').")
        stars = pd.to_numeric(df[star_src], errors="coerce").fillna(0).astype(int)
        df["overall_sentiment"] = np.where(stars<=2, "neg", np.where(stars>=4, "pos", "neu"))

    # developer response flag (robust to missing column names)
    if "replyContent" in df.columns:
        rc = df["replyContent"].astype(str)
    elif "developer_response" in df.columns:
        rc = df["developer_response"].astype(str)
    elif "developerResponse" in df.columns:
        rc = df["developerResponse"].astype(str)
    else:
        rc = pd.Series([""] * len(df))
    df["developer_response_flag"] = rc.str.len().gt(0)

    # --- bank neg share with 95% CI ---
    rows = []
    for bank, g in df.groupby("bank"):
        n = len(g)
        k = (g["overall_sentiment"]=="neg").sum()
        p = (k / n) if n else np.nan
        lo, hi = wilson_ci(k, n) if n else (np.nan, np.nan)
        rows.append({"bank":bank, "n":n, "neg_share":p, "ci_low":lo, "ci_high":hi})
    bank_ci = pd.DataFrame(rows).sort_values("neg_share", ascending=False)
    bank_ci.to_csv(out_dir / "bank_neg_share_ci.csv", index=False)

    # chi-square: sentiment distribution differs by bank?
    bank_sent = df.groupby(["bank","overall_sentiment"]).size().unstack(fill_value=0)
    chi2, p, dof, _ = chi2_contingency(bank_sent.values)
    with open(out_dir / "bank_sentiment_chi2.txt","w",encoding="utf-8") as f:
        f.write(f"Chi2={chi2:.3f}, dof={dof}, p={p:.6g}\n")
        f.write(bank_sent.to_string())

    # --- aspect-level (conditional on aspect=1) neg share + CI ---
    aspect_rows = []
    for a in ASPECTS:
        col = f"aspect_{a}"
        if col not in df.columns:
            continue
        mask = df[col].astype(bool)
        sub = df[mask]
        n = len(sub)
        if n == 0:
            continue
        k = (sub["overall_sentiment"]=="neg").sum()
        p = k/n
        lo, hi = wilson_ci(k, n)
        aspect_rows.append({"aspect":a, "n":n, "neg_share":p, "ci_low":lo, "ci_high":hi})
    asp_ci = pd.DataFrame(aspect_rows).sort_values("neg_share", ascending=False)
    asp_ci.to_csv(out_dir / "aspect_neg_share_ci.csv", index=False)

    # chi-square across aspects (rows=neg/neu/pos; cols=aspects with any 1s)
    cats = ["neg","neu","pos"]
    cols = []
    names = []
    for a in ASPECTS:
        col = f"aspect_{a}"
        if col in df.columns and df[col].astype(bool).any():
            sub = df[df[col].astype(bool)]
            col_counts = sub["overall_sentiment"].value_counts().reindex(cats, fill_value=0)
            cols.append(col_counts.values)
            names.append(a)
    if len(cols) >= 2:
        table = np.vstack(cols).T  # 3 x K
        chi2_a, p_a, dof_a, _ = chi2_contingency(table)
        with open(out_dir / "aspect_sentiment_chi2.txt","w",encoding="utf-8") as f:
            f.write(f"Chi2={chi2_a:.3f}, dof={dof_a}, p={p_a:.6g}\n")
            f.write("Rows=neg/neu/pos; Cols=aspects (ordered)\n")
            f.write(pd.DataFrame(table, index=cats, columns=names).to_string())

    print("Saved: bank_neg_share_ci.csv, bank_sentiment_chi2.txt, aspect_neg_share_ci.csv, aspect_sentiment_chi2.txt")

if __name__ == "__main__":
    main()

"""
USAGE:
python .\src\step_5_b_sig_tests.py `
  --in_csv ".\data\clean\annotation_auto.csv" `
  --out_dir ".\data\derived\ctabs"
"""