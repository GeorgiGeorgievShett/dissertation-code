#!/usr/bin/env python3
"""
Normalize + enrich Google Play reviews for UK banks.

Inputs (directory):
  data/raw/*.csv or *.xlsx with columns:
    A=reviewId, B=bank, C=userName, D=content, E=score,
    F=at, G=replyContent, H=repliedAt, I=reviewCreatedVersion, J=thumbsUpCount

Outputs:
  data/clean/reviews_clean.csv               # all reviews, normalized & de-identified
  data/clean/dev_responses.csv               # developer replies (one row per replied review)

Notes:
- Masks emails, phone numbers, IBAN/card-ish strings.
- Keeps both raw text and a normalized `text_norm`.
- Timestamps coerced to UTC ISO-8601.
"""

import argparse
import re
from pathlib import Path
from typing import List

import pandas as pd

# ---------- Helpers ----------

URL_RE   = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMOJI_RE = re.compile(
    r"[\U0001F1E0-\U0001F1FF"  # flags
    r"\U0001F300-\U0001F5FF"   # symbols & pictographs
    r"\U0001F600-\U0001F64F"   # emoticons
    r"\U0001F680-\U0001F6FF"   # transport & map
    r"\U0001F700-\U0001F77F"   # alchemical
    r"\U0001F780-\U0001F7FF"   # geometric extended
    r"\U0001F800-\U0001F8FF"
    r"\U0001F900-\U0001F9FF"
    r"\U0001FA00-\U0001FA6F"
    r"\U00002600-\U000026FF"   # misc symbols
    r"\U00002700-\U000027BF"   # dingbats
    r"]+",
    flags=re.UNICODE
)

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\-\s]{7,}\d)\b")
CARD_RE  = re.compile(r"\b(?:\d[ -]*?){12,19}\b")  # crude PAN-ish
IBAN_RE  = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b", re.IGNORECASE)

# canonicalize common security tokens to stable forms for regex/patterns
CANON_MAP = [
    (re.compile(r"\bone[\-\s]?time(?:\s+pass(?:code|word))?\b", re.IGNORECASE), " otp "),
    (re.compile(r"\b2[\-\s]?fa\b", re.IGNORECASE), " 2fa "),
    (re.compile(r"\btwo[\-\s]?factor\b", re.IGNORECASE), " 2fa "),
    (re.compile(r"\bsca\b", re.IGNORECASE), " sca "),
    (re.compile(r"\bstrong\s+customer\s+authentication\b", re.IGNORECASE), " sca "),
    (re.compile(r"\b3d\s?secure|3ds\b", re.IGNORECASE), " 3ds "),
]

def to_iso_utc(x: str) -> str:
    if x is None or x == "" or (isinstance(x, float) and pd.isna(x)):
        return ""
    ts = pd.to_datetime(x, errors="coerce", utc=True)
    return "" if pd.isna(ts) else ts.isoformat()

def mask_pii(s: str) -> str:
    if not isinstance(s, str): return ""
    s2 = EMAIL_RE.sub("[REDACTED_EMAIL]", s)
    s2 = PHONE_RE.sub("[REDACTED_PHONE]", s2)
    s2 = IBAN_RE.sub("[REDACTED_IBAN]", s2)
    s2 = CARD_RE.sub("[REDACTED_CARD]", s2)
    return s2

def normalize_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.replace("\u200b", " ")  # zero-width
    s = URL_RE.sub(" ", s)
    s = EMOJI_RE.sub(" ", s)
    s = mask_pii(s)
    s = s.lower()
    # canonical tokens
    for pat, repl in CANON_MAP:
        s = pat.sub(repl, s)
    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=0)
    else:
        return pd.DataFrame()

def load_raw_folder(raw_dir: Path) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for p in raw_dir.glob("*"):
        if p.suffix.lower() not in {".csv", ".xlsx", ".xls"}:
            continue
        df = read_any(p)
        if df is None or df.empty:
            continue

        # Map columns by the A–J layout you provided
        colmap = {
            "reviewId": "reviewId",
            "bank": "bank",
            "userName": "userName",
            "content": "content",
            "score": "score",
            "at": "at",
            "replyContent": "replyContent",
            "repliedAt": "repliedAt",
            "reviewCreatedVersion": "reviewCreatedVersion",
            "thumbsUpCount": "thumbsUpCount",
        }
        # Allow some flexibility if headers differ
        df = df.rename(columns={c: c.strip() for c in df.columns})

        # Build a uniform frame
        out = pd.DataFrame()
        for k in colmap:
            out[k] = df[k] if k in df.columns else ""

        rows.append(out)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_clean", default="data/clean/reviews_clean.csv")
    ap.add_argument("--out_dev", default="data/clean/dev_responses.csv")
    ap.add_argument("--min_chars", type=int, default=10, help="drop reviews shorter than this after normalization")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_clean = Path(args.out_clean)
    out_dev = Path(args.out_dev)
    out_clean.parent.mkdir(parents=True, exist_ok=True)
    out_dev.parent.mkdir(parents=True, exist_ok=True)

    df = load_raw_folder(raw_dir)
    if df.empty:
        print("No input rows found in", raw_dir)
        return

    # drop usernames for privacy (keep blank column for schema compatibility)
    df["userName"] = ""

    # timestamps to ISO UTC
    df["at"] = df["at"].apply(to_iso_utc)
    df["repliedAt"] = df["repliedAt"].apply(to_iso_utc)

    # text fields
    df["review_text"] = df["content"].fillna("").astype(str)
    df["text_norm"]   = df["review_text"].apply(normalize_text)

    # basic quality filters
    df = df[df["text_norm"].str.len() >= args.min_chars].copy()

    # dedup: by reviewId when present, else by (bank, text_norm)
    df["reviewId_str"] = df["reviewId"].astype(str)
    if df["reviewId_str"].nunique() >= len(df) * 0.9:
        df = df.drop_duplicates(subset=["reviewId_str"])
    else:
        df = df.drop_duplicates(subset=["bank", "text_norm"])

    # features
    df["star_rating"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
    df["review_len_chars"] = df["text_norm"].str.len()
    df["review_len_words"] = df["text_norm"].str.split().str.len()

    df["developer_response_flag"] = df["replyContent"].fillna("").astype(str).str.strip().ne("")
    # response lag (days)
    at_ts = pd.to_datetime(df["at"], errors="coerce", utc=True)
    rp_ts = pd.to_datetime(df["repliedAt"], errors="coerce", utc=True)
    df["dev_response_lag_days"] = (rp_ts - at_ts).dt.total_seconds() / 86400.0

    # save clean reviews
    keep_cols = [
        "reviewId","bank","review_text","text_norm","star_rating","score",
        "at","replyContent","repliedAt","reviewCreatedVersion","thumbsUpCount",
        "developer_response_flag","dev_response_lag_days",
        "review_len_chars","review_len_words"
    ]
    # fill any missing expected cols
    for c in keep_cols:
        if c not in df.columns:
            df[c] = "" if c not in {"star_rating","developer_response_flag","dev_response_lag_days",
                                    "review_len_chars","review_len_words"} else 0
    df[keep_cols].to_csv(out_clean, index=False, encoding="utf-8")
    print(f"Wrote {len(df):,} rows → {out_clean}")

    # developer responses table
    dev = df[df["developer_response_flag"]].copy()
    dev_out_cols = ["reviewId","bank","replyContent","repliedAt","at","dev_response_lag_days"]
    dev[dev_out_cols].to_csv(out_dev, index=False, encoding="utf-8")
    print(f"Wrote {len(dev):,} developer replies → {out_dev}")

if __name__ == "__main__":
    main()

"""
USAGE:
# from repo root (venv active)
python src/step_2_normalize_enrich.py `
  --raw_dir data/raw `
  --out_clean data/clean/reviews_clean.csv `
  --out_dev data/clean/dev_responses.csv `
  --min_chars 10

"""