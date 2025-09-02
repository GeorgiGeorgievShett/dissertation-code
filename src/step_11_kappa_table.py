import pandas as pd
from pathlib import Path

in_dir  = Path("data/derived/kappa")
out_dir = Path("reports/tables"); out_dir.mkdir(parents=True, exist_ok=True)

summ  = pd.read_csv(in_dir/"kappa_summary.csv")
macro = pd.read_csv(in_dir/"kappa_macro_means.csv")

cols = [
    "aspect","n_presence_pairs","pct_agree_presence","kappa_presence","ac1_presence","pabak_presence",
    "n_polarity_pairs","pct_agree_polarity","kappa_polarity","ac1_polarity","pabak_polarity"
]
summ = summ[cols].copy()

# round for presentation
for c in summ.columns:
    if c.startswith(("pct_","kappa","ac1","pabak")):
        summ[c] = summ[c].round(3)

summ.to_csv(out_dir/"table_kappa.csv", index=False, encoding="utf-8")
print("Wrote", out_dir/"table_kappa.csv")

# Optional: LaTeX
try:
    with open(out_dir/"table_kappa.tex","w",encoding="utf-8") as f:
        f.write(summ.to_latex(index=False, escape=True))
    print("Wrote", out_dir/"table_kappa.tex")
except Exception:
    pass

"""
USAGE:
python src\step_11_kappa_table.py
"""