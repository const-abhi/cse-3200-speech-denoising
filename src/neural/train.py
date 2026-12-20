import csv, time
import numpy as np, librosa, torch
from torch.utils.data import Dataset, DataLoader
from src.config import *
from src.data.mix import load_noise_bank, make_pair
from src.neural.model import Denoiser

CROP, BATCH, EPOCHS, LR = 32000, 16, 12, 1e-3   # 2 s crops


def mag(x):
    return np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)).astype(np.float32)


class PairDataset(Dataset):
    def __init__(self, split, bank, train):
        with open(MANIFEST) as fh:
            self.rows = [r for r in csv.DictReader(fh) if r["split"] == split]
        self.bank, self.train = bank, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        clean, noisy, _ = make_pair(self.rows[i], self.bank)
        if len(clean) < CROP:
            pad = CROP - len(clean)
            clean, noisy = np.pad(clean, (0, pad)), np.pad(noisy, (0, pad))
        s = np.random.randint(0, len(clean) - CROP + 1) if self.train else 0
        return torch.from_numpy(mag(noisy[s:s + CROP])), torch.from_numpy(mag(clean[s:s + CROP]))


def run_epoch(model, loader, opt=None):
    total = 0.0
    for noisy, clean in loader:
        enhanced = model(noisy) * noisy
        loss = torch.mean(((enhanced + 1e-6) ** 0.3 - (clean + 1e-6) ** 0.3) ** 2)
        if opt:
            opt.zero_grad()
            loss.backward()
            opt.step()
        total += loss.item() * len(noisy)
    return total / len(loader.dataset)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    bank = load_noise_bank()
    train = DataLoader(PairDataset("train", bank, True), batch_size=BATCH, shuffle=True,
                       num_workers=4, persistent_workers=True)
    val = DataLoader(PairDataset("val", bank, False), batch_size=BATCH, num_workers=2)
    model = Denoiser()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    print("parameters:", sum(p.numel() for p in model.parameters()))

    best, log = 1e9, []
    (ROOT / "models").mkdir(exist_ok=True)
    for ep in range(1, EPOCHS + 1):
        t = time.time()
        model.train()
        tl = run_epoch(model, train, opt)
        model.eval()
        with torch.no_grad():
            vl = run_epoch(model, val)
        log.append({"epoch": ep, "train_loss": tl, "val_loss": vl})
        if vl < best:
            best = vl
            torch.save(model.state_dict(), ROOT / "models/cnn.pt")
        print(f"epoch {ep}: train {tl:.4f}  val {vl:.4f}  ({time.time() - t:.0f}s)", flush=True)

    with open(ROOT / "data/results/train_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_loss"])
        w.writeheader()
        w.writerows(log)
