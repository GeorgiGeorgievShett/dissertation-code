# src2/kappa_plot_bars.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

summ = pd.read_csv("data/derived/kappa/kappa_summary.csv")
fig_dir = Path("reports/figures"); fig_dir.mkdir(parents=True, exist_ok=True)

order = summ.sort_values("ac1_presence")["aspect"]
for metric in ["kappa_presence","ac1_presence"]:
    plt.figure()
    plot = summ.set_index("aspect").loc[order, metric]
    plot.plot(kind="bar")
    plt.title(f"{metric.replace('_',' ').title()} by aspect (presence)")
    plt.ylabel(metric)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir/f"{metric}_by_aspect_presence.png", dpi=200)
    plt.close()
print("Saved figures to", fig_dir)


"""
USAGE:
python src\step_12_kappa_plot_bars.py

"""