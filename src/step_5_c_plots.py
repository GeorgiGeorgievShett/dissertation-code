#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def barh(df, x, y, title, outpath):
    plt.figure()
    df = df.copy().sort_values(x)
    plt.barh(df[y], df[x])
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctabs_dir", required=True, help="data/derived/ctabs")
    ap.add_argument("--fig_dir", required=True, help="reports/figures")
    args = ap.parse_args()

    fig_dir = Path(args.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)

    # Bank neg share CI
    bank = pd.read_csv(Path(args.ctabs_dir,"bank_neg_share_ci.csv"))
    barh(bank, "neg_share", "bank", "Negative share by bank (95% CIs in table)", fig_dir/"bank_neg_share.png")

    # Aspect neg share CI
    asp = pd.read_csv(Path(args.ctabs_dir,"aspect_neg_share_ci.csv"))
    barh(asp, "neg_share", "aspect", "Negative share within aspect=1", fig_dir/"aspect_neg_share.png")

    print("Saved figures to", fig_dir)

if __name__ == "__main__":
    main()

"""
USAGE:
python src/step_5_c_plots.py `
  --ctabs_dir data/derived/ctabs `
  --fig_dir reports/figures
"""