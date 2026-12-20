import numpy as np
import librosa
from src.config import N_FFT, HOP

NOISE_FRAMES = 6   # leading frames assumed to contain noise only (~96 ms)


def _stft(x):
    return librosa.stft(x, n_fft=N_FFT, hop_length=HOP)


def _istft(D, n):
    return librosa.istft(D, hop_length=HOP, length=n)


def spectral_subtraction(noisy, floor=0.02):
    D = _stft(noisy)
    mag = np.abs(D)
    noise = mag[:, :NOISE_FRAMES].mean(axis=1, keepdims=True)
    gain = np.maximum(1 - noise / (mag + 1e-12), floor)
    return _istft(gain * D, len(noisy))


def wiener(noisy, xi_min=0.01):
    D = _stft(noisy)
    mag = np.abs(D)
    noise_psd = (mag[:, :NOISE_FRAMES] ** 2).mean(axis=1, keepdims=True)
    xi = np.maximum(mag ** 2 / (noise_psd + 1e-12) - 1, xi_min)   # a priori SNR estimate
    return _istft(xi / (1 + xi) * D, len(noisy))
