#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def save_bar(df, x, y, title, outpath):
    plt.figure()
    order = df[x].tolist() if x=="bank" else None
    plt.bar(df[x], df[y])
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctabs_dir", required=True, help="data/derived/ctabs_proxy")
    ap.add_argument("--fig_dir", required=True, help="reports/figures")
    args = ap.parse_args()
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)

    bank = pd.read_csv(Path(args.ctabs_dir,"bank_proxy_vs_secneg.csv"))
    bank = bank.sort_values("proxy_mean")
    save_bar(bank, "bank", "proxy_mean", "Avg proxy score by bank", Path(args.fig_dir,"proxy_mean_by_bank.png"))
    save_bar(bank, "bank", "secneg_rate", "Security-negative rate (responded set)", Path(args.fig_dir,"secneg_rate_by_bank.png"))

    # proxy_bin vs secneg stacked (optional)
    ct2 = pd.read_csv(Path(args.ctabs_dir,"ctab_proxy_bin_vs_secneg.csv"))
    pivot = ct2.pivot(index="proxy_bin", columns="security_negative_any", values="pct_within_bin").fillna(0)
    pivot.columns = ["not_secneg","secneg"] if 0 in pivot.columns else [str(c) for c in pivot.columns]

    plt.figure()
    bottom = np.zeros(len(pivot))
    for col in pivot.columns:
        vals = pivot[col].values
        plt.bar(pivot.index.astype(str), vals, bottom=bottom, label=col)
        bottom += vals
    plt.legend(title="security_negative_any")
    plt.title("Security-negative share by proxy score bin (responded reviews)")
    plt.tight_layout()
    plt.savefig(Path(args.fig_dir,"secneg_by_proxy_bin.png"), dpi=200)
    plt.close()

    print("Saved figures to", args.fig_dir)

if __name__ == "__main__":
    main()

"""USAGE:
python src/step_7_e_proxy_plots.py `
  --ctabs_dir data/derived/ctabs_proxy `
  --fig_dir reports/figures
"""