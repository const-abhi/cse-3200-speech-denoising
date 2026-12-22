import glob
import numpy as np, pandas as pd
from src.config import ROOT

res = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "data/results/results_*.csv"))])
key = ["clip", "noise", "snr_in"]
rng = np.random.default_rng(0)


def paired(metric, a, b):
    p = res.pivot_table(index=key, columns="method", values=metric)
    d = (p[a] - p[b]).groupby(level="clip").mean().to_numpy()   # one value per utterance
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi


for metric in ["pesq", "stoi", "snr_gain"]:
    for a, b in [("cnn", "spec_sub"), ("cnn", "wiener"), ("cnn", "noisy"),
                 ("spec_sub", "noisy"), ("wiener", "noisy")]:
        if metric == "snr_gain" and b == "noisy":
            continue
        m, lo, hi = paired(metric, a, b)
        print(f"{metric:9s} {a:9s} - {b:9s} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
