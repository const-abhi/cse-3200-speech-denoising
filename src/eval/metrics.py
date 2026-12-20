import numpy as np
from pesq import pesq
from pystoi import stoi
from src.config import SR


def snr_db(clean, est):
    return 10 * np.log10(np.sum(clean ** 2) / (np.sum((clean - est) ** 2) + 1e-12))


def evaluate(clean, est):
    n = min(len(clean), len(est))
    clean, est = clean[:n], est[:n]
    try:
        p = pesq(SR, clean, est, "wb")
    except Exception:
        p = float("nan")
    return {"pesq": p, "stoi": stoi(clean, est, SR), "snr_db": snr_db(clean, est)}
