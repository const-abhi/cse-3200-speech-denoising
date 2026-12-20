import csv, random
from collections import Counter
import numpy as np
import librosa, soundfile as sf
from src.config import *

DEMAND_ENVS = ["STRAFFIC", "PRESTO", "SPSQUARE", "NPARK"]
NOISES = DEMAND_ENVS + ["wind"]
DEMAND_SECONDS = {"train": (0, 200), "val": (200, 240), "test": (240, 300)}
ESC_FOLD_SPLIT = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}


def load_noise_bank():
    bank = {}
    for env in DEMAND_ENVS:
        y, _ = librosa.load(DEMAND / env / "ch01.wav", sr=SR)
        bank[env] = {s: y[a * SR:b * SR] for s, (a, b) in DEMAND_SECONDS.items()}
    parts = {"train": [], "val": [], "test": []}
    with open(ESC / "meta/esc50.csv") as fh:
        for r in csv.DictReader(fh):
            if r["category"] == "wind":
                y, _ = librosa.load(ESC / "audio" / r["filename"], sr=SR)
                parts[ESC_FOLD_SPLIT[int(r["fold"])]].append(y)
    bank["wind"] = {s: np.concatenate(v) for s, v in parts.items()}
    return bank


def get_noise(track, n, start):
    if len(track) < n:
        track = np.tile(track, int(np.ceil(n / len(track))))
    start = start % (len(track) - n + 1)
    return track[start:start + n]


def mix_at_snr(clean, noise, snr_db):
    p_clean = np.mean(clean ** 2)
    p_noise = np.mean(noise ** 2)
    alpha = np.sqrt(p_clean / (10 ** (snr_db / 10)) / (p_noise + 1e-12))
    scaled = alpha * noise
    return clean + scaled, scaled


def build_manifest():
    rng = random.Random(SEED)
    with open(SPEECH_CSV) as fh:
        speech = list(csv.DictReader(fh))
    rows = []
    for s in speech:
        if s["split"] == "test":      # every test utterance gets every condition
            combos = [(n, snr) for n in NOISES for snr in SNRS]
        else:                         # train: 3 random mixtures, val: 1
            k = 3 if s["split"] == "train" else 1
            combos = [(rng.choice(NOISES), rng.choice(SNRS)) for _ in range(k)]
        for noise, snr in combos:
            rows.append({"split": s["split"], "clean_path": s["path"], "noise": noise,
                         "snr_db": snr, "noise_start": rng.randrange(10 ** 7), "seed": SEED})
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def make_pair(row, bank):
    clean, _ = sf.read(ROOT / row["clean_path"], dtype="float32")
    noise = get_noise(bank[row["noise"]][row["split"]], len(clean), int(row["noise_start"]))
    noisy, scaled = mix_at_snr(clean, noise, float(row["snr_db"]))
    return clean, noisy, scaled


if __name__ == "__main__":
    bank = load_noise_bank()
    for name, d in bank.items():
        print(name, {s: round(len(v) / SR) for s, v in d.items()}, "seconds")
    rows = build_manifest()
    print("mixtures per split:", dict(Counter(r["split"] for r in rows)))
    worst = 0.0
    for r in random.Random(0).sample(rows, 200):
        clean, noisy, scaled = make_pair(r, bank)
        measured = 10 * np.log10(np.sum(clean ** 2) / np.sum(scaled ** 2))
        worst = max(worst, abs(measured - float(r["snr_db"])))
    print("max SNR error over 200 mixtures (dB):", round(worst, 5))
