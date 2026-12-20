import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import csv, time, statistics
import numpy as np
import torch.nn as nn
from src.config import *
from src.data.mix import load_noise_bank, make_pair
from src.classical.methods import spectral_subtraction, wiener
from src.neural.infer import cnn_enhance, _model

bank = load_noise_bank()
with open(MANIFEST) as fh:
    row = next(r for r in csv.DictReader(fh)
               if r["split"] == "test" and r["noise"] == "STRAFFIC" and r["snr_db"] == "5")
_, noisy, _ = make_pair(row, bank)
clip = np.resize(noisy, 4 * SR).astype(np.float32)      # 4-second clip


def latency_ms(fn, reps=30):
    for _ in range(5):
        fn(clip)                                          # warm-up
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(clip)
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1000


params = sum(p.numel() for p in _model.parameters())
macs_frame = sum(m.in_channels * m.out_channels * m.kernel_size[0]
                 for m in _model.modules() if isinstance(m, nn.Conv1d))
rows = []
for name, fn in [("spec_sub", spectral_subtraction), ("wiener", wiener), ("cnn", cnn_enhance)]:
    ms = latency_ms(fn)
    rows.append({"method": name, "latency_ms_per_4s": round(ms, 1), "rtf": round(ms / 4000, 4),
                 "params": params if name == "cnn" else 0,
                 "size_mb": round(params * 4 / 1e6, 2) if name == "cnn" else 0,
                 "macs_per_second_M": round(macs_frame * SR / HOP / 1e6, 1) if name == "cnn" else ""})

with open(ROOT / "data/results/efficiency.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
