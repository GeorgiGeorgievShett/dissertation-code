#!/usr/bin/env python3
import argparse, re
from pathlib import Path
import pandas as pd

# Aspect regex (complements your prefilter flags)
PAT_FRAUD_SCAM = re.compile(r"\b(fraud|scam|phish|smish|vish|spoof|unauthori[sz]ed)\b", re.I)
PAT_SUPPORT    = re.compile(r"\b(support|customer\s*service|help\s*desk|agent|advisor|complaint|contacted)\b", re.I)
PAT_COMMS      = re.compile(r"\b(explain|explanation|unclear|confus(?:e|ing)|warning|notice|message|popup|prompt|notify|instruction)\b", re.I)

def load_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    # choose best text column
    if "text_norm" in df.columns and df["text_norm"].notna().any():
        df["review_text"] = df["text_norm"].fillna("").astype(str)
    elif "review_text" in df.columns:
        df["review_text"] = df["review_text"].fillna("").astype(str)
    elif "content" in df.columns:
        df["review_text"] = df["content"].fillna("").astype(str)
    else:
        raise SystemExit("No text column found (expected text_norm or review_text or content).")
    # ensure star rating
    if "star_rating" not in df.columns and "score" in df.columns:
        df["star_rating"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
    return df

def star_to_sentiment(star: int) -> str:
    if star <= 2: return "neg"
    if star >= 4: return "pos"
    return "neu"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/derived/reviews_security_prefilter.csv")
    ap.add_argument("--out_csv", required=True, help="data/clean/annotation_auto.csv")
    args = ap.parse_args()

    df = load_df(args.in_csv)
    # Work only on security candidates if the column exists; else use all
    if "security_candidate" in df.columns:
        work = df[df["security_candidate"]].copy()
    else:
        work = df.copy()

    txt = work["review_text"].fillna("")

    # Aspect presence (prefer your prefilter diagnostics if present)
    work["aspect_auth_sca"]            = work.get("pref_auth_sca", pd.Series(False, index=work.index)).astype(bool)
    work["aspect_biometrics"]          = work.get("pref_biometrics", pd.Series(False, index=work.index)).astype(bool)
    work["aspect_device_binding"]      = work.get("pref_device", pd.Series(False, index=work.index)).astype(bool)
    work["aspect_payment_verification"]= work.get("pref_verifyhold", pd.Series(False, index=work.index)).astype(bool)
    work["aspect_fraud_scam"]          = txt.str.contains(PAT_FRAUD_SCAM)
    work["aspect_support"]             = txt.str.contains(PAT_SUPPORT)
    work["aspect_comm_clarity"]        = txt.str.contains(PAT_COMMS)

    # Polarity per aspect from star bands
    for a in ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]:
        work[f"pol_{a}"] = work["star_rating"].apply(star_to_sentiment)

    # Overall security-negative marker: any aspect present AND negative star band
    aspect_cols = [c for c in work.columns if c.startswith("aspect_")]
    work["any_aspect_present"] = work[aspect_cols].any(axis=1)
    work["overall_sentiment"]  = work["star_rating"].apply(star_to_sentiment)
    work["security_negative_any"] = work["any_aspect_present"] & (work["overall_sentiment"] == "neg")

    # Minimal, appendix-ready table
    out_cols = ["reviewId","bank","review_text","star_rating"] \
               + aspect_cols \
               + [f"pol_{a}" for a in ["auth_sca","biometrics","device_binding","payment_verification","fraud_scam","support","comm_clarity"]] \
               + ["security_negative_any","any_aspect_present","developer_response_flag","review_len_words","review_len_chars","at","repliedAt"]
    for c in out_cols:
        if c not in work.columns:
            work[c] = ""  # keep schema stable

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    work[out_cols].to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Wrote {len(work):,} rows → {args.out_csv}")

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_4_auto_labels.py `
  --in_csv data/derived/reviews_security_prefilter.csv `
  --out_csv data/clean/annotation_auto.csv
"""