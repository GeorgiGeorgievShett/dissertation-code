# src2/step_8b_topic_examples.py
#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

def pick_text(df):
    for c in ["text_norm","review_text","content"]:
        if c in df.columns: return df[c].fillna("").astype(str)
    raise SystemExit("No text column found.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="data/derived/reviews_security_prefilter.csv")
    ap.add_argument("--assign_csv", required=True, help="data/derived/review_topic_assignments.csv")
    ap.add_argument("--n_topics", type=int, default=8)
    ap.add_argument("--top_n", type=int, default=15)
    ap.add_argument("--out_csv", required=True, help="data/derived/topic_examples.csv")
    args = ap.parse_args()

    df  = pd.read_csv(args.in_csv)
    txt = pick_text(df)

    vect = TfidfVectorizer(max_features=20000, min_df=5, max_df=0.8,
                           ngram_range=(1,2), stop_words="english")
    X = vect.fit_transform(txt.values)

    nmf = NMF(n_components=args.n_topics, random_state=42, init="nndsvd", max_iter=400)
    W = nmf.fit_transform(X)  # doc-topic weights

    # get best reviews per topic by weight
    rows = []
    for k in range(args.n_topics):
        idx = W[:, k].argsort()[::-1][:args.top_n]
        for rank, i in enumerate(idx, 1):
            rows.append({
                "topic": k,
                "topic_weight": float(W[i, k]),
                "reviewId": df.loc[i, "reviewId"] if "reviewId" in df.columns else i,
                "bank": df.loc[i, "bank"] if "bank" in df.columns else "",
                "star_rating": df.loc[i, "star_rating"] if "star_rating" in df.columns else "",
                "text": txt.iloc[i][:1000]
            })
    out = pd.DataFrame(rows)

    # optional: attach labels if you made topic_labels.csv
    lab_path = Path(args.out_csv).parent / "topic_labels.csv"
    if lab_path.exists():
        lab = pd.read_csv(lab_path)
        out = out.merge(lab, on="topic", how="left")

    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print("Wrote:", args.out_csv)

if __name__ == "__main__":
    main()

"""
USAGE:
"""