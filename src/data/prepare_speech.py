import csv, random
import librosa, soundfile as sf
from src.config import *


def find_dir(keyword):
    for p in VB.rglob("*"):
        if p.is_dir() and keyword in p.name.lower() and "__MACOSX" not in str(p):
            if any(not f.name.startswith("._") for f in p.glob("*.wav")):
                return p
    raise SystemExit(f"No folder containing '{keyword}' found under {VB}")


train_dir, test_dir = find_dir("trainset"), find_dir("testset")
print("train dir:", train_dir)
print("test dir: ", test_dir)

def wavs(d):
    return sorted(f for f in d.glob("*.wav") if not f.name.startswith("._"))

rng = random.Random(SEED)
train_pick = rng.sample(wavs(train_dir), N_TRAIN + N_VAL)
test_pick = rng.sample(wavs(test_dir), N_TEST)
plan = ([("train", f) for f in train_pick[:N_TRAIN]]
        + [("val", f) for f in train_pick[N_TRAIN:]]
        + [("test", f) for f in test_pick])

rows = []
for split, f in plan:
    out = CLEAN16 / split / f.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        y, _ = librosa.load(f, sr=SR)
        sf.write(out, y, SR, subtype="PCM_16")
    rows.append({"split": split, "file": f.name, "path": str(out.relative_to(ROOT))})

SPEECH_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(SPEECH_CSV, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["split", "file", "path"])
    w.writeheader()
    w.writerows(rows)
print("written:", len(rows), "utterances")
