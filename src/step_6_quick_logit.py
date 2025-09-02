#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ASPECTS = ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]

def build_security_negative_any(df: pd.DataFrame):
    """
    Returns (y, used_star_fallback: bool).
    Priority: existing 'security_negative_any' -> aspect polarity -> star <= 2.
    """
    if "security_negative_any" in df.columns:
        y = pd.to_numeric(df["security_negative_any"], errors="coerce").fillna(0).astype(int)
        return y, False

    pol_cols = [f"pol_{a}" for a in ASPECTS if f"pol_{a}" in df.columns]
    if pol_cols:
        neg_any = np.zeros(len(df), dtype=int)
        for c in pol_cols:
            neg_any = np.where(df[c].astype(str).str.lower().eq("neg"), 1, neg_any)
        return pd.Series(neg_any, index=df.index), False

    stars = pd.to_numeric(df.get("star_rating", df.get("score")), errors="coerce")
    return (stars <= 2).fillna(0).astype(int), True

def drop_constant_and_duplicates(X: pd.DataFrame) -> pd.DataFrame:
    # drop constant columns
    nunique = X.nunique(dropna=False)
    X = X.loc[:, nunique > 1]
    # drop exact duplicate columns
    # transpose->drop_duplicates->transpose trick
    X = X.T.drop_duplicates().T
    return X

def drop_highly_collinear(X: pd.DataFrame, threshold=0.999) -> pd.DataFrame:
    if X.shape[1] <= 2:
        return X
    corr = X.corr().abs()
    np.fill_diagonal(corr.values, 0.0)
    to_drop = set()
    for col in corr.columns:
        if col in to_drop:
            continue
        dupes = corr.index[(corr[col] >= threshold) & (~corr.index.isin(to_drop))].tolist()
        # If any highly correlated with 'col', drop the later ones
        for d in dupes:
            if d != col:
                to_drop.add(d)
    if to_drop:
        return X.drop(columns=list(to_drop))
    return X

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/clean/annotation_auto.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.in_csv)

    # -------- Outcome
    y, used_star_fallback = build_security_negative_any(df)

    # -------- Predictors
    parts = []

    # bank dummies
    if "bank" not in df.columns:
        raise SystemExit("Column 'bank' not found.")
    bank_d = pd.get_dummies(df["bank"].astype("category"), drop_first=True, prefix="bank")
    parts.append(bank_d)

    # developer response flag
    reply = df.get("replyContent")
    dev_resp = (reply.astype(str).str.len().gt(0).astype(int) if reply is not None
                else pd.Series(0, index=df.index, name="dev_resp"))
    dev_resp.name = "dev_resp"
    parts.append(dev_resp)

    # text length (log chars)
    review_text = df.get("review_text", df.get("content", pd.Series("", index=df.index)))
    log_len_chars = np.log1p(review_text.astype(str).str.len()).rename("log_len_chars")
    parts.append(log_len_chars)

    # star rating control (only if outcome NOT built from stars)
    if not used_star_fallback:
        star = pd.to_numeric(df.get("star_rating", df.get("score")), errors="coerce").fillna(0).rename("star_rating")
        parts.append(star)

    # aspect presence flags if available
    for a in ASPECTS:
        col = f"aspect_{a}"
        if col in df.columns:
            parts.append(df[col].astype(bool).astype(int).rename(col))

    # assemble X and coerce numeric
    X = pd.concat(parts, axis=1).apply(pd.to_numeric, errors="coerce").astype(float)

    # align y and X, drop bad rows
    y = pd.to_numeric(y, errors="coerce").astype(float)
    good = X.notna().all(axis=1) & y.notna()
    X = X.loc[good].copy()
    y = y.loc[good].copy()

    # add constant
    X = sm.add_constant(X, has_constant="add")

    # prune constants/duplicates first
    X = drop_constant_and_duplicates(X)

    # quick sanity
    if y.nunique() < 2:
        raise SystemExit("Outcome has no variation after cleaning (all 0 or all 1). Cannot fit Logit.")

    # try fit; if singular, prune high collinearity and retry up to 3 times
    attempts = 0
    while True:
        attempts += 1
        try:
            model = sm.Logit(y, X).fit(disp=False)
            break
        except np.linalg.LinAlgError:
            if attempts > 3:
                # dump design for debugging
                X.to_csv(out_dir / "model_X_debug.csv", index=False)
                y.to_csv(out_dir / "model_y_debug.csv", index=False)
                raise SystemExit("Singular matrix after multiple attempts. "
                                 "Wrote model_X_debug.csv and model_y_debug.csv for inspection.")
            # drop highly collinear columns and try again
            X = drop_highly_collinear(X, threshold=0.999)

            # also drop any columns that turned constant after prior drops
            X = drop_constant_and_duplicates(X)

            # ensure constant still there
            if "const" not in X.columns:
                X = sm.add_constant(X, has_constant="add")

    # outputs
    summ_path = out_dir / "model_security_negative_logit_SUMMARY.txt"
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(model.summary2().as_text())

    conf = model.conf_int()
    out_or = pd.DataFrame({
        "term": model.params.index,
        "OR": np.exp(model.params).values,
        "CI_low": np.exp(conf[0]).values,
        "CI_high": np.exp(conf[1]).values,
        "p_value": model.pvalues.values
    })
    out_or.to_csv(out_dir / "model_security_negative_logit_OR.csv", index=False)

    # also save design matrices for reproducibility
    X.to_csv(out_dir / "model_X_debug.csv", index=False)
    y.to_csv(out_dir / "model_y_debug.csv", index=False)

    print("Saved:",
          summ_path,
          out_dir / "model_security_negative_logit_OR.csv",
          out_dir / "model_X_debug.csv",
          out_dir / "model_y_debug.csv", sep="\n")

if __name__ == "__main__":
    main()


"""
USAGE:
python src/step_6_quick_logit.py `
  --in_csv data/clean/annotation_auto.csv `
  --out_dir data/derived
"""