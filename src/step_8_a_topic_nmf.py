#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/derived/reviews_security_prefilter.csv")
    ap.add_argument("--out_dir", required=True, help="data/derived")
    ap.add_argument("--n_topics", type=int, default=8)
    ap.add_argument("--max_features", type=int, default=20000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)

    # Coalesce bank if previous merges left bank_x/bank_y around
    if "bank" not in df.columns:
        if "bank_x" in df.columns or "bank_y" in df.columns:
            bx = df["bank_x"] if "bank_x" in df.columns else None
            by = df["bank_y"] if "bank_y" in df.columns else None
            df["bank"] = bx.where(bx.notna(), by) if bx is not None else by
            for c in ("bank_x", "bank_y"):
                if c in df.columns:
                    df = df.drop(columns=c)

    # If prefilter flag exists, keep only candidates
    if "security_candidate" in df.columns:
        df = df[df["security_candidate"] == True].copy()

    # Choose best text column
    if "text_norm" in df.columns and df["text_norm"].notna().any():
        txt = df["text_norm"].fillna("").astype(str)
    elif "review_text" in df.columns:
        txt = df["review_text"].fillna("").astype(str)
    elif "content" in df.columns:
        txt = df["content"].fillna("").astype(str)
    else:
        raise SystemExit("No text column found (expected one of: text_norm, review_text, content).")

    # Drop empty texts
    keep = txt.str.len() >= 5
    df = df[keep].copy()
    txt = txt[keep]
    if df.empty:
        raise SystemExit("No non-empty texts to model after filtering.")

    # Vectorize (TF-IDF on 1-2 grams)
    vect = TfidfVectorizer(
        max_features=args.max_features,
        min_df=5, max_df=0.8,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X = vect.fit_transform(txt.values)

    # NMF topics
    nmf = NMF(n_components=args.n_topics, random_state=42, init="nndsvd", max_iter=400)
    W = nmf.fit_transform(X)   # doc-topic weights
    H = nmf.components_        # topic-term weights

    # Top terms per topic
    terms = vect.get_feature_names_out()
    rows = []
    for k in range(args.n_topics):
        idx = H[k].argsort()[::-1][:15]
        rows.append({"topic": k, "top_terms": ", ".join(terms[i] for i in idx)})
    pd.DataFrame(rows).to_csv(out_dir / "topics_top_terms.csv", index=False)

    # Dominant topic per review
    dom = W.argmax(axis=1)
    assign = df[["reviewId", "bank"]].copy() if "reviewId" in df.columns else df[["bank"]].copy()
    assign["topic"] = dom
    assign.to_csv(out_dir / "review_topic_assignments.csv", index=False)

    # Topic prevalence by bank (use transform to avoid index mismatch)
    prev = (assign.groupby(["bank", "topic"], observed=True)
                  .size()
                  .reset_index(name="n"))
    if not prev.empty:
        prev["pct"] = prev["n"] / prev.groupby("bank", observed=True)["n"].transform("sum")
    else:
        prev["pct"] = []
    prev.to_csv(out_dir / "topic_prevalence_by_bank.csv", index=False)

    print("Wrote topics_top_terms.csv, review_topic_assignments.csv, topic_prevalence_by_bank.csv")

if __name__ == "__main__":
    main()

"""
USAGE:
python src\step_8_a_topic_nmf.py `
>>   --in_csv data/derived/reviews_security_prefilter.csv `
>>   --out_dir data/derived `
>>   --n_topics 8
  """