import csv
from pathlib import Path
import soundfile as sf

ROOT = Path("data/raw/demand")
OUT = Path("data/metadata/demand_inventory.csv")

rows, errors = [], 0
for path in sorted(ROOT.rglob("*.wav")):
    try:
        info = sf.info(path)
        rows.append({
            "path": str(path), "environment": path.parent.name, "file": path.name,
            "sr": info.samplerate, "channels": info.channels,
            "frames": info.frames, "duration_s": round(info.duration, 2),
            "subtype": info.subtype, "status": "ok",
        })
    except Exception as e:
        errors += 1
        rows.append({"path": str(path), "environment": path.parent.name,
                     "file": path.name, "status": f"error: {e}"})

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "environment", "file", "sr", "channels",
                                      "frames", "duration_s", "subtype", "status"])
    w.writeheader()
    w.writerows(rows)

print("Total inspected:", len(rows), "| Errors:", errors)
print("Environments:", sorted({r["environment"] for r in rows}))
