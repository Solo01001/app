"""Small NumPy signal helpers: gap filling, Savitzky-Golay smoothing/derivatives."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def odd_window(fps: float, seconds: float, minimum: int = 5) -> int:
    w = max(minimum, int(round(fps * seconds)))
    return w if w % 2 == 1 else w + 1


@lru_cache(maxsize=64)
def _savgol_coeffs(window: int, poly: int, deriv: int) -> np.ndarray:
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    A = np.vander(x, poly + 1, increasing=True)          # (window, poly+1)
    pinv = np.linalg.pinv(A)                             # (poly+1, window)
    fact = float(np.prod(np.arange(1, deriv + 1))) if deriv else 1.0
    return pinv[deriv] * fact


def savgol(y: np.ndarray, window: int, poly: int = 2, deriv: int = 0, dt: float = 1.0) -> np.ndarray:
    """Savitzky-Golay filter along axis 0 (works on (N,) or (N, ...) arrays).

    Edges use mirror padding. With deriv=1 the result is d/dt (units per dt).
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    if n < 3:
        return y.copy() if deriv == 0 else np.zeros_like(y)
    window = min(window, n if n % 2 == 1 else n - 1)
    if window < poly + 2:
        poly = max(0, window - 2)
    half = window // 2
    c = _savgol_coeffs(window, poly, deriv)
    pad = [(half, half)] + [(0, 0)] * (y.ndim - 1)
    yp = np.pad(y, pad, mode="reflect") if n > half else np.pad(y, pad, mode="edge")
    # correlate along axis 0
    out = np.zeros_like(y)
    for k in range(window):
        out += c[k] * yp[k:k + n]
    return out / (dt ** deriv)


def medfilt(y: np.ndarray, k: int = 5) -> np.ndarray:
    """Running median along axis 0 (odd k). Removes 1-2 frame tracking spikes."""
    y = np.asarray(y, dtype=float)
    if k < 3 or len(y) < k:
        return y.copy()
    half = k // 2
    pad = [(half, half)] + [(0, 0)] * (y.ndim - 1)
    yp = np.pad(y, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(yp, k, axis=0)   # (N, ..., k)
    return np.median(win, axis=-1)


def fill_gaps(y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate rows of y (N, ...) where valid is False."""
    y = np.array(y, dtype=float)
    valid = np.asarray(valid, bool)
    if valid.all() or not valid.any():
        return y
    idx = np.arange(len(y))
    flat = y.reshape(len(y), -1)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = valid & np.isfinite(col)
        if ok.sum() == 0:
            continue
        flat[:, c] = np.interp(idx, idx[ok], col[ok])
    return flat.reshape(y.shape)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs of consecutive True values."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
