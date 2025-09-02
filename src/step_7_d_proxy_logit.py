#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning
import warnings

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", PerfectSeparationWarning)

def build_design(df: pd.DataFrame, bin_proxy: bool, include_star: bool):
    # Keep only responded reviews
    if "developer_response_flag" not in df.columns:
        raise SystemExit("developer_response_flag missing. Run step_7_b_merge_proxy first.")
    sub = df[df["developer_response_flag"] == 1].copy()
    if sub.empty:
        raise SystemExit("No responded reviews found in merged file.")

    # Outcome
    if "security_negative_any" not in sub.columns:
        raise SystemExit("security_negative_any missing in input.")
    y = sub["security_negative_any"].astype(int)

    # Bank (fallback to 'unknown' if missing)
    if "bank" not in sub.columns:
        sub["bank"] = "unknown"
    X_list = []

    # Bank dummies (drop first to avoid the dummy trap)
    bank_d = pd.get_dummies(sub["bank"].astype(str), drop_first=True, prefix="bank")
    X_list.append(bank_d)

    # Proxy score (filled)
    proxy = sub.get("proxy_score_filled", sub.get("proxy_score", np.nan)).fillna(0)

    if bin_proxy:
        # Bin into {0, 1–2, 3+} to reduce separation risk
        bins = [-0.1, 0, 2, 10]
        labels = ["proxy_0", "proxy_1_2", "proxy_3plus"]
        proxy_bin = pd.cut(proxy.clip(lower=0, upper=10), bins=bins, labels=labels)
        proxy_d = pd.get_dummies(proxy_bin, drop_first=True)  # baseline: proxy_0
        X_list.append(proxy_d)
    else:
        # Use clipped integer 0–5
        proxy_i = proxy.clip(lower=0, upper=5).round().astype(int)
        X_list.append(pd.DataFrame({"proxy_score": proxy_i}, index=sub.index))

    # Star rating control (optional)
    if include_star:
        stars = pd.to_numeric(sub.get("star_rating", sub.get("score")), errors="coerce").fillna(0)
        X_list.append(pd.DataFrame({"star_rating": stars}, index=sub.index))

    # Text length (log chars)
    txt = sub.get("review_text", sub.get("content", "")).astype(str)
    log_len_chars = np.log1p(txt.str.len())
    X_list.append(pd.DataFrame({"log_len_chars": log_len_chars}, index=sub.index))

    # Concatenate & add constant
    X = pd.concat(X_list, axis=1)

    # Drop any all-NaN / zero-variance columns (stability)
    X = X.dropna(axis=1, how="all")
    nunique = X.nunique(dropna=False)
    X = X.loc[:, nunique > 1]

    # Add constant last
    X = sm.add_constant(X, has_constant="add")

    # Ensure purely numeric dtypes
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    y = pd.to_numeric(y, errors="coerce").fillna(0).astype(float)

    return y, X

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/derived/annotation_with_proxy.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived/models_proxy")
    ap.add_argument("--no_star", action="store_true", help="drop star_rating control (robustness)")
    ap.add_argument("--alpha", type=float, default=0.1, help="ridge strength for regularized fallback")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.in_csv)

    # ---- responded only ----
    if "developer_response_flag" not in df.columns:
        raise SystemExit("developer_response_flag not found in input.")
    sub = df[df["developer_response_flag"] == 1].copy()
    if sub.empty:
        raise SystemExit("No responded reviews found in merged file.")

    # Outcome
    if "security_negative_any" not in sub.columns:
        raise SystemExit("security_negative_any not found in input.")
    y = sub["security_negative_any"].astype(int)

    # ---- predictors ----
    # bank dummies
    if "bank" not in sub.columns:
        raise SystemExit("'bank' column not found in input.")
    X = pd.get_dummies(sub["bank"], drop_first=True, prefix="bank")

    # proxy score (filled)
    if "proxy_score_filled" not in sub.columns:
        raise SystemExit("proxy_score_filled not found in input.")
    X["proxy_score"] = pd.to_numeric(sub["proxy_score_filled"], errors="coerce").fillna(0).clip(0, 5)

    # star control (optional)
    if not args.no_star:
        stars = pd.to_numeric(sub.get("star_rating", sub.get("score")), errors="coerce").fillna(0)
        X["star_rating"] = stars

    # length control
    txt = sub.get("review_text", sub.get("content", "")).astype(str)
    X["log_len_chars"] = np.log1p(txt.str.len())

    # add constant and ensure numeric dtypes
    X = sm.add_constant(X, has_constant="add")
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    y = y.astype(float)

    # ---- fit: plain first, then ridge fallback if needed ----
    model = None
    conf = None
    try:
        model = sm.Logit(y, X).fit(disp=False)
    except Exception as e:
        print(f"[info] Plain Logit failed ({type(e).__name__}: {e}). Falling back to L2-regularized fit...")

        alphas_to_try = [args.alpha, args.alpha * 2, args.alpha * 5, args.alpha * 10]
        last_err = None
        for a in alphas_to_try:
            try:
                # Per-parameter penalties: zero for intercept, 'a' for others
                alpha_vec = np.full(X.shape[1], a, dtype=float)
                if "const" in X.columns:
                    alpha_vec[X.columns.get_loc("const")] = 0.0

                model = sm.Logit(y, X).fit_regularized(
                    method="l1",      # built-in solver (no cvxopt)
                    alpha=alpha_vec,  # vector => ridge weights per coefficient
                    L1_wt=0.0,        # 0 => pure L2 (ridge)
                    maxiter=1000,
                    disp=False,
                )
                print(f"[info] Regularized logit converged with alpha={a}")
                break
            except Exception as ee:
                last_err = ee
                print(f"[warn] regularized fit failed at alpha={a}: {type(ee).__name__}: {ee}")

        if model is None:
            raise SystemExit(f"Regularized fit failed after trying {alphas_to_try}. Last error: {last_err}")

        # conf_int is not reliable/available for regularized fits; keep None
        conf = None

    # ---- export OR table + summary ----
    params = model.params
    OR = np.exp(params)

    if conf is None:
        # no confidence intervals (regularized) → NaN
        or_ci = pd.DataFrame({
            "term": params.index,
            "OR": OR.values,
            "CI_low": np.nan,
            "CI_high": np.nan,
            "p_value": model.pvalues if hasattr(model, "pvalues") else np.nan,
        })
    else:
        ci = model.conf_int()
        or_ci = pd.DataFrame({
            "term": params.index,
            "OR": OR.values,
            "CI_low": np.exp(ci[0].values),
            "CI_high": np.exp(ci[1].values),
            "p_value": model.pvalues,
        })

    or_ci.to_csv(out_dir / "proxy_effect_logit_OR.csv", index=False)

    # summary text (summary2 may not be implemented for regularized; fall back gracefully)
    summary_path = out_dir / "proxy_effect_logit_SUMMARY.txt"
    try:
        txt_summary = model.summary2().as_text()
    except Exception:
        try:
            txt_summary = model.summary().as_text()
        except Exception:
            txt_summary = "Summary not available for regularized model.\n\nCoefficients (log-odds):\n" + params.to_string()

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(txt_summary)

    print("Saved proxy-effect model outputs to", out_dir)

if __name__ == "__main__":
    main()


"""
USAGE:
python src/step_7_d_proxy_logit.py `
  --in_csv data/derived/annotation_with_proxy.csv `
  --out_dir data/derived/models_proxy
  """