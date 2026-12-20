import numpy as np, torch, librosa
from src.config import ROOT, N_FFT, HOP
from src.neural.model import Denoiser

torch.set_num_threads(1)
_model = Denoiser()
_model.load_state_dict(torch.load(ROOT / "models/cnn.pt", map_location="cpu"))
_model.eval()


def cnn_enhance(noisy):
    D = librosa.stft(noisy, n_fft=N_FFT, hop_length=HOP)
    mag = np.abs(D).astype(np.float32)
    with torch.no_grad():
        mask = _model(torch.from_numpy(mag)[None]).numpy()[0]
    return librosa.istft(mask * D, hop_length=HOP, length=len(noisy))
