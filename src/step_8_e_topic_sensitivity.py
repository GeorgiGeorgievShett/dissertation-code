# src2/step_8d_topic_sensitivity.py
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

def top_terms(H, terms, k, n=12):
    idx = H[k].argsort()[::-1][:n]
    return ", ".join(terms[i] for i in idx)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv); txt = pick_text(df)
    vect = TfidfVectorizer(max_features=20000, min_df=5, max_df=0.8,
                           ngram_range=(1,2), stop_words="english")
    X = vect.fit_transform(txt.values); terms = vect.get_feature_names_out()

    rows = []
    for k in [6,8,10]:
        nmf = NMF(n_components=k, random_state=42, init="nndsvd", max_iter=400)
        H = nmf.fit_transform(X.T).T if False else NMF(n_components=k, random_state=42, init="nndsvd", max_iter=400).fit(X).components_
        # (above line ensures same fit as step_8; kept simple:)
        nmf = NMF(n_components=k, random_state=42, init="nndsvd", max_iter=400)
        H = nmf.fit(X).components_
        for t in range(k):
            rows.append({"n_topics": k, "topic": t, "top_terms": top_terms(H, terms, t)})
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print("Wrote", args.out_csv)

if __name__ == "__main__":
    main()
