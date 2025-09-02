#!/usr/bin/env python3
import argparse, re, os, glob
from pathlib import Path
import pandas as pd

# High-signal security tokens
HIGH_SIGNAL = r"(?:\b(?:otp|one[-\s]?time(?:\s+pass(?:code|word))?|2fa|two[-\s]?factor|mfa|sca|strong\s+customer\s+authentication|fraud|scam|phishing|smishing|vishing|spoof(?:ing)?|unauthori[sz]ed|chargeback|authorised\s*push\s*payment|app\s*fraud|app\s*scam|beneficiar(?:y|ies)|payee|3d\s*secure|3ds|step[-\s]?up|device\s*bind(?:ing)?|re[-\s]?bind|activation\s*code|verification\s*code)\b)"
GEN_AUTH    = r"(?:\b(?:login|log\s*in|log\s*out|sign\s*in|password|passcode|pin|security\s*(?:code|check)|locked\s*out|account\s*locked)\b)"
BIOMETRIC   = r"(?:\b(?:biometric|fingerprint|face\s*id|touch\s*id|face\s*unlock|facial\s*recognition)\b)"
DEVICE      = r"(?:\b(?:device|new\s*phone|upgrade|re\s*register|re[-\s]?register|register\s*this\s*device|linked\s*device|trusted\s*device|binding)\b)"
VERIFY_HOLD = r"(?:\b(?:verify|verification|held|on\s*hold|pending\s*review|blocked|cancelled\s*payment|payment\s*review|security\s*check|declined\s*by\s*security)\b)"
PROBLEM     = r"(?:\b(?:fail(?:ed|s|ing)?|won't|cant|can't|cannot|unable|not\s*work(?:ing)?|error|bug|issue|stuck|freeze[sd]?|crash(?:ed|es)?|lock(?:ed)?\s*out|blocked|declined|refuse[sd]?|reject(?:ed|s)?|delay(?:ed|s)?|timeout|time\s*out|hold|on\s*hold)\b)"
GENERIC_RESET_ONLY = r"^\s*(i\s+)?(just\s+)?(forgot|forget|reset(?:ting)?)\s+(my\s+)?(password|pin)\s*[.!?]*\s*$"
NEG_EXCLUDE = r"(?:\b(?:ads?|advert|dark\s*mode|theme|font|widget|notification\s*settings?|battery|storage|loan\s*offers?|mortgage|insurance|travel\s*card|crypto|stock\s*prices?)\b)"

def read_any(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        return pd.read_csv(path, dtype=str)
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str, engine="openpyxl")
    return pd.DataFrame()

def load_from_dir(raw_dir: str) -> pd.DataFrame:
    patterns = ["*.csv","*.CSV","*.xlsx","*.XLSX"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(raw_dir, pat)))
    # ignore standalone dev response dumps
    files = [f for f in files if "dev_response" not in os.path.basename(f).lower()]
    print(f"[debug] Found {len(files)} files in {raw_dir} (dev_response files ignored)")
    dfs = []
    for f in files:
        try:
            df = read_any(f)
        except Exception as e:
            print(f"[warn] skipping {f}: {e}")
            continue
        if df is None or df.empty:
            continue
        df.columns = [c.strip() for c in df.columns]
        # keep a common superset; fill missing cols for stability
        want = [
            "reviewId","bank","review_text","content","text_norm","score","at",
            "replyContent","repliedAt","reviewCreatedVersion","thumbsUpCount"
        ]
        for c in want:
            if c not in df.columns:
                df[c] = ""
        dfs.append(df[want].copy())
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def load_input(in_csv: str | None, raw_dir: str | None) -> pd.DataFrame:
    if in_csv:
        if "dev_response" in os.path.basename(in_csv).lower():
            raise SystemExit("Refusing to read a dev_responses file as input. Use reviews_clean.csv or raw dumps.")
        df = read_any(in_csv)
        if df is None or df.empty:
            return pd.DataFrame()
        df.columns = [c.strip() for c in df.columns]
        want = [
            "reviewId","bank","review_text","content","text_norm","score","at",
            "replyContent","repliedAt","reviewCreatedVersion","thumbsUpCount"
        ]
        for c in want:
            if c not in df.columns:
                df[c] = ""
        return df[want].copy()
    return load_from_dir(raw_dir)

def pick_text_columns(df: pd.DataFrame, concat_reply: bool) -> tuple[pd.Series, pd.Series]:
    # choose review text column: prefer text_norm, else review_text, else content
    if "text_norm" in df.columns and df["text_norm"].notna().any():
        base = df["text_norm"].fillna("").astype(str)
    elif "review_text" in df.columns and df["review_text"].notna().any():
        base = df["review_text"].fillna("").astype(str)
    elif "content" in df.columns and df["content"].notna().any():
        base = df["content"].fillna("").astype(str)
    else:
        raise SystemExit("Could not find a review text column (expected 'text_norm' or 'review_text' or 'content').")
    if concat_reply and "replyContent" in df.columns:
        txt = (base + " " + df["replyContent"].fillna("").astype(str)).astype(str)
    else:
        txt = base
    return base, txt

def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--in_csv", help="Single CSV/XLSX to read (e.g., data/clean/reviews_clean.csv)")
    g.add_argument("--raw_dir", help="Folder with raw/clean .csv/.xlsx (dev_response files auto-ignored)")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--mode", choices=["strict","balanced","broad"], default="balanced")
    ap.add_argument("--require_problem", action="store_true")
    ap.add_argument("--exclude_generic_reset", action="store_true")
    ap.add_argument("--sample_matches", type=int, default=0)
    ap.add_argument("--concat_reply", action="store_true", help="Also match on developer reply text")
    args = ap.parse_args()

    df = load_input(args.in_csv, args.raw_dir)
    if df.empty:
        print("No input rows found."); return

    base, txt = pick_text_columns(df, args.concat_reply)

    # compile regex
    pat_high   = re.compile(HIGH_SIGNAL, re.I)
    pat_auth   = re.compile(GEN_AUTH,    re.I)
    pat_bio    = re.compile(BIOMETRIC,   re.I)
    pat_dev    = re.compile(DEVICE,      re.I)
    pat_vh     = re.compile(VERIFY_HOLD, re.I)
    pat_prob   = re.compile(PROBLEM,     re.I)
    pat_reset  = re.compile(GENERIC_RESET_ONLY, re.I)
    pat_neg    = re.compile(NEG_EXCLUDE, re.I)

    has_high = txt.str.contains(pat_high)
    has_auth = txt.str.contains(pat_auth)
    has_bio  = txt.str.contains(pat_bio)
    has_dev  = txt.str.contains(pat_dev)
    has_vh   = txt.str.contains(pat_vh)
    has_prob = txt.str.contains(pat_prob)
    has_neg  = txt.str.contains(pat_neg)

    # diagnostics columns
    df["pref_auth_sca"]   = has_auth | has_high
    df["pref_biometrics"] = has_bio
    df["pref_device"]     = has_dev
    df["pref_verifyhold"] = has_vh
    df["pref_highsignal"] = has_high

    if args.mode == "strict":
        candidate = has_high
    elif args.mode == "broad":
        candidate = has_high | has_auth | has_bio | has_dev | has_vh
    else:  # balanced
        candidate = has_high | has_auth | has_bio | has_dev | has_vh

    if args.require_problem:
        candidate &= has_prob
    if args.exclude_generic_reset:
        # match against *base* user review text (not replies)
        candidate &= ~base.str.match(pat_reset)

    # exclude non-security topics when they appear
    candidate &= ~has_neg

    df["security_candidate"] = candidate

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8")

    total = len(df); kept = int(candidate.sum())
    rate = round(100*kept/max(1,total), 1)
    print(f"Flagged {kept}/{total} reviews as security candidates ({rate}%).")
    if args.sample_matches and kept:
        print("\nSample matches:")
        # print from the best-available user text column
        preview_col = "review_text" if "review_text" in df.columns else ("content" if "content" in df.columns else "text_norm")
        for s in df.loc[candidate, preview_col].head(args.sample_matches):
            print("-", (s[:200]+"…") if isinstance(s,str) and len(s)>200 else s)

if __name__ == "__main__":
    main()


"""
Usage:
python src/step_3_security_prefilter.py `
  --in_csv data/clean/reviews_clean.csv `
  --out_csv data/derived/reviews_security_prefilter.csv `
  --mode balanced `
  --exclude_generic_reset `
  --sample_matches 10
"""