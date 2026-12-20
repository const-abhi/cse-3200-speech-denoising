from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# paths
VB = ROOT / "data/raw/voicebank-demand"
DEMAND = ROOT / "data/raw/demand"
ESC = ROOT / "data/raw/ESC-50"
CLEAN16 = ROOT / "data/processed/clean16k"
SPEECH_CSV = ROOT / "data/metadata/speech_subset.csv"
MANIFEST = ROOT / "data/metadata/mix_manifest.csv"

# signal settings
SR = 16000
N_FFT = 512
HOP = 256

# experiment settings
SEED = 42
SNRS = [0, 5, 10]
N_TRAIN, N_VAL, N_TEST = 2700, 300, 100
