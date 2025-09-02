#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

YES = {"1","y","yes","true","t"}
NO  = {"0","n","no","false","f"}

def to01(x):
    s = str(x).strip().lower() if pd.notna(x) else ""
    if s in YES: return 1
    if s in NO:  return 0
    try:
        v = int(float(s))
        if v in (0,1): return v
    except Exception:
        pass
    return np.nan

def to_pol(x):
    s = str(x).strip().lower() if pd.notna(x) else ""
    if s in ("neg","negative","-1"): return "neg"
    if s in ("neu","neutral","0"):   return "neu"
    if s in ("pos","positive","1"):  return "pos"
    return np.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1_csv", required=True)
    ap.add_argument("--r2_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--strategy", choices=["r1_fallback","agree_only","prefer_agree_else_r1"],
                    default="prefer_agree_else_r1",
                    help="r1_fallback: use R1, fill gaps from R2; agree_only: keep only agreements; prefer_agree_else_r1: agree if possible else R1.")
    args = ap.parse_args()

    r1 = pd.read_csv(args.r1_csv)
    r2 = pd.read_csv(args.r2_csv)

    # keep only the fields we need
    keep = ["reviewId","bank","review_text"] + \
           [f"aspect_{a}" for a in ASPECTS] + \
           [f"pol_{a}" for a in ASPECTS]
    for df in (r1, r2):
        for c in keep:
            if c not in df.columns:
                df[c] = np.nan
        df.columns = [c.strip() for c in df.columns]

    m = r1.merge(r2, on="reviewId", suffixes=("_r1","_r2"), how="inner")

    out = m[["reviewId"]].copy()
    # bring one bank/text column (preferring r1)
    out["bank"] = m.get("bank_r1", m.get("bank_r2",""))
    out["review_text"] = m.get("review_text_r1", m.get("review_text_r2",""))

    # Build silver labels
    for a in ASPECTS:
        p1 = m[f"aspect_{a}_r1"].apply(to01)
        p2 = m[f"aspect_{a}_r2"].apply(to01)
        q1 = m[f"pol_{a}_r1"].apply(to_pol)
        q2 = m[f"pol_{a}_r2"].apply(to_pol)

        pres = pd.Series(index=m.index, dtype="float")
        pol  = pd.Series(index=m.index, dtype="object")

        if args.strategy == "r1_fallback":
            pres = p1.where(~p1.isna(), p2)
            pol  = q1.where(~q1.isna(), q2)
            # if final presence != 1, blank polarity
            pol.loc[pres != 1] = np.nan

        elif args.strategy == "agree_only":
            agree_pres = (p1.notna() & p2.notna() & (p1 == p2))
            pres = p1.where(agree_pres, np.nan)
            agree_pol = (p1.eq(1) & p2.eq(1) & q1.notna() & q2.notna() & (q1 == q2))
            pol = q1.where(agree_pol, np.nan)

        else:  # prefer_agree_else_r1 (default)
            # presence
            agree_pres = (p1.notna() & p2.notna() & (p1 == p2))
            pres = p1.where(agree_pres, np.nan)
            pres = pres.where(pres.notna(), p1)   # fall back to R1
            pres = pres.where(pres.notna(), p2)   # then R2 if R1 missing
            # polarity
            agree_pol = (p1.eq(1) & p2.eq(1) & q1.notna() & q2.notna() & (q1 == q2))
            pol = q1.where(agree_pol, np.nan)
            pol = pol.where(pol.notna(), q1)      # fall back to R1
            pol = pol.where(pol.notna(), q2)      # then R2
            pol.loc[pres != 1] = np.nan

        out[f"aspect_{a}"] = pres.astype("Int64")  # keep NA as <NA>
        out[f"pol_{a}"]    = pol

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Wrote silver labels → {args.out_csv}")
    print("Strategy:", args.strategy)

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_13_a_kappa_apply_silver.py `
>>   --r1_csv data/clean/annotation_rater1.csv `
>>   --r2_csv data/clean/annotation_rater2.csv `
>>   --out_csv data/derived/kappa/annotation_silver.csv `
>>   --strategy prefer_agree_else_r1
  """