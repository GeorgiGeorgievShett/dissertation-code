#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

def series_fallback(df, cols, fill=""):
    for c in cols:
        if c in df.columns:
            return df[c]
    return pd.Series([fill]*len(df), index=df.index)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived/models")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.in_csv)

    # ---- outcome (neg if stars <= 2) ----
    stars = pd.to_numeric(series_fallback(df, ["star_rating","score"]), errors="coerce")
    df["neg_star"] = (stars <= 2).astype(int)
    df = df.loc[stars.notna()].copy()   # drop missing outcome

    # ---- predictors (ensure numeric) ----
    for a in ASPECTS:
        col = f"aspect_{a}"
        df[col] = df[col].astype(bool).astype(int) if col in df.columns else 0

    reply = series_fallback(df, ["replyContent","developer_response","response_text"], fill="").astype(str)
    df["developer_response_flag"] = reply.str.len().gt(0).astype(int)

    text = series_fallback(df, ["review_text","content","text"], fill="").astype(str)
    df["review_length"] = text.str.len().astype(int)

    if "bank" not in df.columns:
        raise SystemExit("Missing 'bank' column.")

    X_bank = pd.get_dummies(df["bank"], drop_first=True)
    X = pd.concat(
        [X_bank,
         df[[f"aspect_{a}" for a in ASPECTS]],
         df[["developer_response_flag","review_length"]]],
        axis=1
    )

    # coerce EVERYTHING to numeric float; replace inf/NaN; drop zero-variance cols
    X = X.replace([np.inf, -np.inf], np.nan).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = X.loc[:, X.nunique() > 1]
    X = sm.add_constant(X, has_constant="add").astype(float)

    y = pd.to_numeric(df["neg_star"], errors="coerce").astype(int)

    # quick sanity dump (handy if anything breaks again)
    X.assign(y=y).head(10).to_csv(out_dir/"model_matrix_preview.csv", index=False)

    model = sm.Logit(y, X).fit(disp=False)

    # odds ratios + 95% CI
    params = model.params
    conf   = model.conf_int()
    OR     = np.exp(params)
    OR_lo  = np.exp(conf[0])
    OR_hi  = np.exp(conf[1])

    pd.DataFrame({
        "var": OR.index,
        "OR": OR.values,
        "CI_low": OR_lo.values,
        "CI_high": OR_hi.values
    }).to_csv(out_dir/"model_security_negative_logit_OR.csv", index=False)

    with open(out_dir/"model_security_negative_logit_SUMMARY.txt","w",encoding="utf-8") as f:
        f.write(model.summary().as_text())

    print("Saved model outputs to", out_dir)

if __name__ == "__main__":
    main()


"""
USAGE:
python src/step_5_d_quick_models.py `
  --in_csv data/clean/annotation_auto.csv `
  --out_dir data/derived/models
"""