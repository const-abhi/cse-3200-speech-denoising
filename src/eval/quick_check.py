import csv, time
import soundfile as sf
from src.config import MANIFEST, CLEAN16
from src.data.mix import load_noise_bank, make_pair
from src.classical.methods import spectral_subtraction, wiener
from src.eval.metrics import evaluate

bank = load_noise_bank()
with open(MANIFEST) as fh:
    rows = [r for r in csv.DictReader(fh)
            if r["split"] == "test" and r["noise"] == "STRAFFIC" and r["snr_db"] == "5"][:5]

clean, _, _ = make_pair(rows[0], bank)
print("harness check, clean vs clean:", evaluate(clean, clean))   # PESQ ~4.6, STOI 1.0

methods = {"noisy": lambda x: x, "spec_sub": spectral_subtraction, "wiener": wiener}
for name, fn in methods.items():
    scores = []
    t = time.time()
    for r in rows:
        clean, noisy, _ = make_pair(r, bank)
        scores.append(evaluate(clean, fn(noisy)))
    mean = {k: round(sum(s[k] for s in scores) / len(scores), 3) for k in scores[0]}
    print(name, mean, f"({time.time() - t:.1f}s for 5 files)")

# save one example to listen to
clean, noisy, _ = make_pair(rows[0], bank)
out = CLEAN16.parent / "demo"
out.mkdir(exist_ok=True)
sf.write(out / "clean.wav", clean, 16000)
sf.write(out / "noisy.wav", noisy, 16000)
sf.write(out / "spec_sub.wav", spectral_subtraction(noisy), 16000)
sf.write(out / "wiener.wav", wiener(noisy), 16000)
