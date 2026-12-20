import csv, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa, librosa.display
from src.config import ROOT, SR, N_FFT, HOP, MANIFEST
from src.data.mix import load_noise_bank, make_pair
from src.classical.methods import spectral_subtraction, wiener
from src.neural.infer import cnn_enhance

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
res = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "data/results/results_*.csv"))])
order = [m for m in ["noisy", "spec_sub", "wiener", "cnn"] if m in res.method.unique()]
noises = ["STRAFFIC", "SPSQUARE", "PRESTO", "NPARK", "wind"]

# Figure 1: metrics by noise type
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (m, title) in zip(axes, [("pesq", "PESQ"), ("stoi", "STOI"), ("snr_gain", "SNR improvement (dB)")]):
    t = res.groupby(["noise", "method"])[m].mean().unstack()[order].reindex(noises)
    t.plot.bar(ax=ax, legend=False, rot=30)
    ax.set_title(title)
    ax.set_xlabel("")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "fig_by_noise.png", dpi=200)
plt.close()

# Figure 2: training curve
log = pd.read_csv(ROOT / "data/results/train_log.csv")
plt.figure(figsize=(5, 3.2))
plt.plot(log.epoch, log.train_loss, label="train")
plt.plot(log.epoch, log.val_loss, label="validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "fig_training.png", dpi=200)
plt.close()

# Figure 3: spectrograms for one traffic example at 5 dB
bank = load_noise_bank()
with open(MANIFEST) as fh:
    row = next(r for r in csv.DictReader(fh)
               if r["split"] == "test" and r["noise"] == "STRAFFIC" and r["snr_db"] == "5")
clean, noisy, _ = make_pair(row, bank)
signals = {"Clean": clean, "Noisy (5 dB)": noisy, "Spectral subtraction": spectral_subtraction(noisy),
           "Wiener": wiener(noisy), "CNN": cnn_enhance(noisy)}
ref = np.abs(librosa.stft(clean, n_fft=N_FFT, hop_length=HOP)).max()
fig, axes = plt.subplots(1, 5, figsize=(16, 3.2), sharey=True)
for ax, (name, x) in zip(axes, signals.items()):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)), ref=ref)
    librosa.display.specshow(S, sr=SR, hop_length=HOP, x_axis="time", y_axis="hz", ax=ax, vmin=-80, vmax=0)
    ax.set_title(name, fontsize=10)
plt.tight_layout()
plt.savefig(FIG / "fig_spectrograms.png", dpi=200)
plt.close()
print("saved figures to", FIG)
