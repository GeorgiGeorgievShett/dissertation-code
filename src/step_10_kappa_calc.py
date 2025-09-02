#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

YES_TOKENS = {"1","y","yes","true","t"}
NO_TOKENS  = {"0","n","no","false","f"}
POL_MAP    = {"neg":0, "neu":1, "pos":2}  # for weighted κ if used

def to01(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if s == "": return np.nan
    if s in YES_TOKENS: return 1
    if s in NO_TOKENS:  return 0
    try:
        v = int(float(s))
        if v in (0,1): return v
    except Exception:
        pass
    return np.nan

def to_pol(x):
    if pd.isna(x): return np.nan
    s = str(x).strip().lower()
    if s in ("neg","negative","-1"): return "neg"
    if s in ("neu","neutral","0"):   return "neu"
    if s in ("pos","positive","1"):  return "pos"
    return np.nan

def safe_kappa(a, b, weights=None):
    a = pd.Series(a); b = pd.Series(b)
    df = pd.DataFrame({"a":a, "b":b}).dropna()
    if df.empty: return np.nan
    try:
        return cohen_kappa_score(df["a"], df["b"], weights=weights)
    except TypeError:
        return cohen_kappa_score(df["a"], df["b"])

def percent_agree(a, b):
    df = pd.DataFrame({"a":a, "b":b}).dropna()
    if df.empty: return np.nan
    return float((df["a"] == df["b"]).mean())

def pabak(po):
    # prevalence-adjusted, bias-adjusted kappa
    return np.nan if pd.isna(po) else (2*po - 1)

def gwet_ac1(a, b, labels):
    """
    Gwet's AC1 for nominal categories.
    Ref formula: AC1 = (Po - Pe_ac1) / (1 - Pe_ac1)
    where Pe_ac1 = sum_k [ p_k * (1 - p_k) ], p_k = average of the raters' proportions for category k.
    """
    df = pd.DataFrame({"a":a, "b":b}).dropna()
    if df.empty: return np.nan
    # Po
    po = (df["a"] == df["b"]).mean()
    # category proportions averaged across raters
    pk = []
    for lab in labels:
        p1 = (df["a"] == lab).mean()
        p2 = (df["b"] == lab).mean()
        pk.append(0.5*(p1 + p2))
    pe_ac1 = np.sum([p*(1-p) for p in pk])
    if np.isclose(1 - pe_ac1, 0): return np.nan
    return (po - pe_ac1) / (1 - pe_ac1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1_csv", required=True, help="data/clean/annotation_rater1.csv")
    ap.add_argument("--r2_csv", required=True, help="data/clean/annotation_rater2.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived/kappa")
    ap.add_argument("--weighted_sent", choices=["none","linear","quadratic"], default="none")
    args = ap.parse_args()

    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    r1 = pd.read_csv(args.r1_csv)
    r2 = pd.read_csv(args.r2_csv)

    m = r1.merge(r2, on="reviewId", suffixes=("_r1","_r2"), how="inner")

    rows = []
    cm_presence_rows = []
    cm_polarity_rows = []
    conflict_rows = []

    for a in ASPECTS:
        p1 = m.get(f"aspect_{a}_r1", pd.Series(dtype=object)).apply(to01)
        p2 = m.get(f"aspect_{a}_r2", pd.Series(dtype=object)).apply(to01)

        # Presence stats
        mask_pres = (~p1.isna()) & (~p2.isna())
        n_pres = int(mask_pres.sum())
        if n_pres > 0:
            po_pres = percent_agree(p1[mask_pres], p2[mask_pres])
            k_pres  = safe_kappa(p1[mask_pres], p2[mask_pres], weights=None)
            pabak_pres = pabak(po_pres)
            ac1_pres = gwet_ac1(p1[mask_pres], p2[mask_pres], labels=[0,1])

            # confusion matrix (order 0,1)
            cm = confusion_matrix(p1[mask_pres], p2[mask_pres], labels=[0,1])
            cm_presence_rows.append({
                "aspect": a, "a0_b0": int(cm[0,0]), "a0_b1": int(cm[0,1]),
                "a1_b0": int(cm[1,0]), "a1_b1": int(cm[1,1]),
                "r1_pos_rate": float((p1[mask_pres]==1).mean()),
                "r2_pos_rate": float((p2[mask_pres]==1).mean())
            })
        else:
            po_pres = np.nan; k_pres = np.nan; pabak_pres = np.nan; ac1_pres = np.nan

        # Polarity stats (only when both presence=1 and both provided polarity)
        q1 = m.get(f"pol_{a}_r1", pd.Series(dtype=object)).apply(to_pol)
        q2 = m.get(f"pol_{a}_r2", pd.Series(dtype=object)).apply(to_pol)
        mask_pol = (p1 == 1) & (p2 == 1) & (~q1.isna()) & (~q2.isna())
        n_pol = int(mask_pol.sum())
        if n_pol > 0:
            po_pol = percent_agree(q1[mask_pol], q2[mask_pol])
            if args.weighted_sent != "none":
                y1 = q1[mask_pol].map(POL_MAP)
                y2 = q2[mask_pol].map(POL_MAP)
                k_pol = safe_kappa(y1, y2, weights=args.weighted_sent)
            else:
                k_pol = safe_kappa(q1[mask_pol], q2[mask_pol], weights=None)
            pabak_pol = pabak(po_pol)
            ac1_pol = gwet_ac1(q1[mask_pol], q2[mask_pol], labels=["neg","neu","pos"])

            # polarity confusion matrix (order neg,neu,pos)
            cm2 = confusion_matrix(q1[mask_pol], q2[mask_pol], labels=["neg","neu","pos"])
            cm_polarity_rows.append({
                "aspect": a,
                "neg_neg": int(cm2[0,0]), "neg_neu": int(cm2[0,1]), "neg_pos": int(cm2[0,2]),
                "neu_neg": int(cm2[1,0]), "neu_neu": int(cm2[1,1]), "neu_pos": int(cm2[1,2]),
                "pos_neg": int(cm2[2,0]), "pos_neu": int(cm2[2,1]), "pos_pos": int(cm2[2,2])
            })
        else:
            po_pol = np.nan; k_pol = np.nan; pabak_pol = np.nan; ac1_pol = np.nan

        rows.append({
            "aspect": a,
            "n_presence_pairs": n_pres,
            "pct_agree_presence": round(float(po_pres), 4) if pd.notna(po_pres) else np.nan,
            "kappa_presence": round(float(k_pres), 4) if pd.notna(k_pres) else np.nan,
            "pabak_presence": round(float(pabak_pres), 4) if pd.notna(pabak_pres) else np.nan,
            "ac1_presence": round(float(ac1_pres), 4) if pd.notna(ac1_pres) else np.nan,
            "n_polarity_pairs": n_pol,
            "pct_agree_polarity": round(float(po_pol), 4) if pd.notna(po_pol) else np.nan,
            "kappa_polarity": round(float(k_pol), 4) if pd.notna(k_pol) else np.nan,
            "pabak_polarity": round(float(pabak_pol), 4) if pd.notna(pabak_pol) else np.nan,
            "ac1_polarity": round(float(ac1_pol), 4) if pd.notna(ac1_pol) else np.nan,
        })

        # (optional) collect conflicts for adjudication (presence only to keep file compact)
        if n_pres > 0:
            pres_disagree = mask_pres & (p1 != p2)
            if pres_disagree.any():
                conflict_rows.extend([{
                    "reviewId": row["reviewId"],
                    "aspect": a,
                    "r1_presence": row.get(f"aspect_{a}_r1",""),
                    "r2_presence": row.get(f"aspect_{a}_r2",""),
                    "r1_polarity": row.get(f"pol_{a}_r1",""),
                    "r2_polarity": row.get(f"pol_{a}_r2","")
                } for _, row in m.loc[pres_disagree, :].iterrows()])

    # Write outputs
    summ = pd.DataFrame(rows)
    summ.to_csv(outdir/"kappa_summary.csv", index=False, encoding="utf-8")

    macro = pd.DataFrame({
        "metric":["kappa_presence_mean","ac1_presence_mean","pabak_presence_mean",
                  "kappa_polarity_mean","ac1_polarity_mean","pabak_polarity_mean",
                  "pct_agree_presence_mean","pct_agree_polarity_mean"],
        "value":[
            float(summ["kappa_presence"].dropna().mean()),
            float(summ["ac1_presence"].dropna().mean()),
            float(summ["pabak_presence"].dropna().mean()),
            float(summ["kappa_polarity"].dropna().mean()),
            float(summ["ac1_polarity"].dropna().mean()),
            float(summ["pabak_polarity"].dropna().mean()),
            float(summ["pct_agree_presence"].dropna().mean()),
            float(summ["pct_agree_polarity"].dropna().mean()),
        ]
    })
    macro.to_csv(outdir/"kappa_macro_means.csv", index=False, encoding="utf-8")

    if cm_presence_rows:
        pd.DataFrame(cm_presence_rows).to_csv(outdir/"kappa_confmat_presence.csv", index=False, encoding="utf-8")
    if cm_polarity_rows:
        pd.DataFrame(cm_polarity_rows).to_csv(outdir/"kappa_confmat_polarity.csv", index=False, encoding="utf-8")
    if conflict_rows:
        pd.DataFrame(conflict_rows).to_csv(outdir/"kappa_conflicts.csv", index=False, encoding="utf-8")

    print("Wrote:", outdir/"kappa_summary.csv")
    print("Wrote:", outdir/"kappa_macro_means.csv")
    if cm_presence_rows: print("Wrote:", outdir/"kappa_confmat_presence.csv")
    if cm_polarity_rows: print("Wrote:", outdir/"kappa_confmat_polarity.csv")
    if conflict_rows: print("Wrote:", outdir/"kappa_conflicts.csv")

if __name__ == "__main__":
    main()


"""
USAGE:
python src/step_10_kappa_calc.py `
  --r1_csv data/clean/annotation_rater1.csv `
  --r2_csv data/clean/annotation_rater2.csv `
  --out_dir data/derived/kappa `
  --weighted_sent quadratic
"""