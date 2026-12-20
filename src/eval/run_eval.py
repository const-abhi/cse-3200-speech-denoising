import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import csv, sys
from multiprocessing import Pool
from src.config import MANIFEST, ROOT
from src.data.mix import load_noise_bank, make_pair
from src.eval.metrics import evaluate, snr_db

OUT = ROOT / "data/results"
_bank, _fns = None, {}


def get_methods(names):
    table = {}
    for n in names:
        if n == "noisy":
            table[n] = lambda x: x
        elif n == "spec_sub":
            from src.classical.methods import spectral_subtraction
            table[n] = spectral_subtraction
        elif n == "wiener":
            from src.classical.methods import wiener
            table[n] = wiener
        elif n == "cnn":
            from src.neural.infer import cnn_enhance
            table[n] = cnn_enhance
        else:
            raise SystemExit(f"unknown method: {n}")
    return table


def init(names):
    global _bank, _fns
    _bank = load_noise_bank()
    _fns = get_methods(names)


def work(row):
    clean, noisy, _ = make_pair(row, _bank)
    base = snr_db(clean, noisy)
    out = []
    for name, fn in _fns.items():
        s = evaluate(clean, fn(noisy))
        out.append({"clip": row["clean_path"].split("/")[-1], "noise": row["noise"],
                    "snr_in": row["snr_db"], "method": name, **s,
                    "snr_gain": s["snr_db"] - base})
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["noisy", "spec_sub", "wiener"]
    with open(MANIFEST) as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    limit = int(os.environ.get("LIMIT", 0))
    rows = rows[:limit] if limit else rows
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with Pool(8, initializer=init, initargs=(names,)) as pool:
        for i, chunk in enumerate(pool.imap(work, rows, chunksize=5), 1):
            results.extend(chunk)
            if i % 100 == 0:
                print(f"{i}/{len(rows)} mixtures done", flush=True)
    path = OUT / ("results_" + "_".join(names) + ".csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("saved", path)
