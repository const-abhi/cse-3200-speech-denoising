import glob
import pandas as pd
from src.config import ROOT

res = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "data/results/results_*.csv"))])
order = [m for m in ["noisy", "spec_sub", "wiener", "cnn"] if m in res.method.unique()]
metrics = ["pesq", "stoi", "snr_gain"]
print("PESQ failures (NaN):", int(res.pesq.isna().sum()))

overall = res.groupby("method")[metrics].mean().reindex(order).round(3)
by_noise = res.groupby(["noise", "method"])[metrics].mean().round(3)
by_snr = res.groupby(["snr_in", "method"])[metrics].mean().round(3)
print("\nOVERALL\n", overall, "\n\nBY NOISE\n", by_noise, "\n\nBY INPUT SNR\n", by_snr)

overall.to_csv(ROOT / "data/results/summary_overall.csv")
by_noise.to_csv(ROOT / "data/results/summary_by_noise.csv")
by_snr.to_csv(ROOT / "data/results/summary_by_snr.csv")
