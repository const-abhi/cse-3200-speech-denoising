import sys, csv, time, subprocess, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st
import librosa, librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import MANIFEST, SR, N_FFT, HOP
from src.data.mix import load_noise_bank, make_pair, NOISES
from src.classical.methods import spectral_subtraction, wiener
from src.neural.infer import cnn_enhance
from src.eval.metrics import evaluate

METHODS = {"Spectral subtraction": spectral_subtraction, "Wiener filter": wiener, "CNN denoiser": cnn_enhance}


@st.cache_resource
def get_bank():
    return load_noise_bank()


@st.cache_data
def test_clips():
    with open(MANIFEST) as fh:
        return sorted({r["clean_path"] for r in csv.DictReader(fh) if r["split"] == "test"})


def play(label, x):
    st.caption(label)
    st.audio(x / max(1.0, float(np.abs(x).max())), sample_rate=SR)


def show_spec(x, title):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    S = librosa.amplitude_to_db(np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    librosa.display.specshow(S, sr=SR, hop_length=HOP, x_axis="time", y_axis="hz", ax=ax, vmin=-80, vmax=0)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def run_methods(noisy):
    out = {}
    for name, fn in METHODS.items():
        t = time.perf_counter()
        y = fn(noisy)
        out[name] = (y, (time.perf_counter() - t) * 1000)
    return out


def load_audio(data, suffix=".wav"):
    """Decode uploaded or recorded bytes to a 16 kHz mono array (max 30 s)."""
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / f"in{suffix}"
        src.write_bytes(data)
        try:
            x, _ = librosa.load(src, sr=SR, duration=30)
        except Exception:
            dst = Path(d) / "out.wav"      # macOS fallback for m4a/aac/mp3
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(src), str(dst)], check=True)
            x, _ = librosa.load(dst, sr=SR, duration=30)
    return x


st.title("Speech denoising: classical DSP vs lightweight CNN")
tab1, tab2 = st.tabs(["Test-set mixture", "Record or upload your own"])

# ---------- Tab 1: controlled test-set mixture with scores ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    clip = c1.selectbox("Test utterance", test_clips(), format_func=lambda p: Path(p).name)
    noise = c2.selectbox("Noise type", NOISES)
    snr = c3.select_slider("Input SNR (dB)", [0, 5, 10], value=5)
    seed = st.number_input("Noise segment seed", 0, 10 ** 6, 1)
    row = {"split": "test", "clean_path": clip, "noise": noise, "snr_db": snr, "noise_start": int(seed)}
    clean, noisy, _ = make_pair(row, get_bank())
    results = run_methods(noisy)

    table = [{"Method": "Noisy input", **{k: round(float(v), 3) for k, v in evaluate(clean, noisy).items()}}]
    for name, (y, ms) in results.items():
        table.append({"Method": name, **{k: round(float(v), 3) for k, v in evaluate(clean, y).items()},
                      "Latency (ms)": round(ms, 1)})
    st.dataframe(table, hide_index=True)

    cols = st.columns(5)
    with cols[0]:
        play("Clean reference", clean)
        show_spec(clean, "Clean")
    with cols[1]:
        play("Noisy input", noisy)
        show_spec(noisy, "Noisy")
    for col, (name, (y, _)) in zip(cols[2:], results.items()):
        with col:
            play(name, y)
            show_spec(y, name)

# ---------- Tab 2: your own audio (microphone or file) ----------
with tab2:
    st.info("Your audio has no clean reference, so PESQ and STOI are not computed. "
            "The classical methods assume the first ~100 ms contains noise only, so start recording "
            "a moment before you speak. The CNN was trained on studio speech with synthetic noise, "
            "so a laptop microphone (different microphone, reverberation) is outside its training conditions.")
    left, right = st.columns(2)
    rec = right.audio_input("Record from your microphone")
    up = left.file_uploader("Or upload a file", type=["wav", "mp3", "m4a", "flac", "ogg"])
    source = rec or up          # a fresh recording takes priority over an uploaded file

    if source:
        suffix = Path(getattr(source, "name", "") or "").suffix or ".wav"
        try:
            x = load_audio(source.getvalue(), suffix)
        except Exception as e:
            st.error(f"Could not decode this audio: {e}")
            st.stop()
        if len(x) < 2 * N_FFT:
            st.warning("The audio is too short to process. Please record at least one second.")
            st.stop()

        results = run_methods(x)
        cols = st.columns(4)
        with cols[0]:
            play("Your input", x)
            show_spec(x, "Input")
        for col, (name, (y, ms)) in zip(cols[1:], results.items()):
            with col:
                play(f"{name} ({ms:.1f} ms)", y)
                show_spec(y, name)