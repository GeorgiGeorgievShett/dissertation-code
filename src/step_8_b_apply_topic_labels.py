# src/step_8_b_apply_topic_labels.py
#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd

def must_exist(p: Path, what: str) -> Path:
    if not p.exists():
        raise FileNotFoundError(f"{what} not found at: {p.resolve()}")
    return p

def build_labels_from_top_terms(tt: pd.DataFrame, n_terms: int) -> pd.DataFrame:
    if "topic" not in tt.columns or "top_terms" not in tt.columns:
        raise ValueError("topics_top_terms.csv must have columns: 'topic', 'top_terms'")
    def mk_label(s: str) -> str:
        terms = [t.strip() for t in str(s).split(",") if t.strip()]
        if not terms:
            return "topic"
        return " + ".join(terms[:max(1, n_terms)])
    lab = tt[["topic", "top_terms"]].copy()
    lab["topic_label"] = lab["top_terms"].apply(mk_label)
    return lab[["topic", "topic_label"]]

def apply_labels(df: pd.DataFrame, labels: pd.DataFrame, mode: str) -> pd.DataFrame:
    out = df.merge(labels, on="topic", how="left")
    if mode == "replace":
        out["topic"] = out["topic_label"].fillna(out["topic"].astype(str))
        out = out.drop(columns=["topic_label"])
    return out

def main():
    ap = argparse.ArgumentParser(
        description="Apply human-readable topic labels derived automatically from topics_top_terms.csv."
    )
    ap.add_argument("--assign_csv", required=True, help="e.g., data/derived/review_topic_assignments.csv")
    ap.add_argument("--prev_csv",   required=True, help="e.g., data/derived/topic_prevalence_by_bank.csv")
    ap.add_argument("--top_terms_csv", default="data/derived/topics_top_terms.csv",
                    help="Path to topics_top_terms.csv (from step_8_a_topic_nmf.py)")
    ap.add_argument("--out_dir",    required=True, help="e.g., data/derived")
    ap.add_argument("--mode", choices=["append", "replace"], default="append",
                    help="append = keep numeric 'topic' and add 'topic_label' (default); replace = overwrite 'topic' with label")
    ap.add_argument("--overwrite", action="store_true",
                    help="Write back into the original filenames instead of *_labeled.csv")
    ap.add_argument("--label_terms", type=int, default=3,
                    help="How many top terms to use when composing a label (default: 3)")

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assign = pd.read_csv(must_exist(Path(args.assign_csv), "Assignment CSV"))
    prev   = pd.read_csv(must_exist(Path(args.prev_csv),   "Prevalence CSV"))
    for name, df in [("assign_csv", assign), ("prev_csv", prev)]:
        if "topic" not in df.columns:
            raise ValueError(f"{name} is missing 'topic' column")

    tt = pd.read_csv(must_exist(Path(args.top_terms_csv), "topics_top_terms CSV"))
    labels = build_labels_from_top_terms(tt, n_terms=args.label_terms)

    assign_l = apply_labels(assign, labels, args.mode)
    prev_l   = apply_labels(prev,   labels, args.mode)

    if args.overwrite:
        out_assign = Path(args.assign_csv)
        out_prev   = Path(args.prev_csv)
    else:
        suffix = "" if args.mode == "replace" else "_labeled"
        out_assign = out_dir / f"review_topic_assignments{suffix}.csv"
        out_prev   = out_dir / f"topic_prevalence_by_bank{suffix}.csv"

    assign_l.to_csv(out_assign, index=False)
    prev_l.to_csv(out_prev, index=False)

    # Optional: also drop a labels snapshot for transparency (not required by pipeline)
    (out_dir / "topic_labels_snapshot.csv").write_text(labels.to_csv(index=False), encoding="utf-8")

    print("Wrote:", out_assign.resolve())
    print("Wrote:", out_prev.resolve())

if __name__ == "__main__":
    main()



"""
USAGE:
python src\step_8_b_apply_topic_labels.py `
  --assign_csv data\derived\review_topic_assignments.csv `
  --prev_csv   data\derived\topic_prevalence_by_bank.csv `
  --out_dir    data\derived `
  --mode append
"""