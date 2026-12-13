"""Low-back curve from the body mask (side view).

The pose landmarks do not include the spine, but the segmentation mask gives
the outline of the back. For every frame we take the torso axis (hip ->
shoulder), cast rays from it toward the back side and find where the mask ends:
that is the back surface. The lumbar curve is how far the lower-back surface
sits *inside* the straight chord between the sacrum and the upper back. More
arch -> larger value. The checks compare it with the rep's start position, so
clothing and body shape cancel out; what is left is the change in mm.
"""
from __future__ import annotations

import cv2
import numpy as np

from .body import Body
from .pose import PoseTrack
from .signal import medfilt, odd_window, savgol

LUMBAR_T = np.linspace(0.18, 0.42, 7)    # fraction of the hip->shoulder axis
SACRAL_T, UPPER_T = 0.02, 0.80


def _edge_distance(mask: np.ndarray, p0: np.ndarray, n: np.ndarray, max_len: float) -> float:
    """Distance along n from p0 until the mask probability drops below 0.5 (sub-pixel)."""
    steps = np.arange(0.0, max_len, 0.5)
    pts = p0[None, :] + steps[:, None] * n[None, :]
    vals = cv2.remap(mask, pts[:, 0].astype(np.float32).reshape(1, -1),
                     pts[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
    inside = vals >= 0.5
    if not inside[:4].any():
        return np.nan
    first_in = int(np.argmax(inside))
    out = np.flatnonzero(~inside[first_in:])
    if not len(out):
        return np.nan
    k = first_in + int(out[0])
    a, b = vals[k - 1], vals[k]
    frac = (a - 0.5) / max(a - b, 1e-6)
    return float(steps[k - 1] + frac * 0.5)


def lumbar_curve_mm(track: PoseTrack, body: Body) -> np.ndarray | None:
    """(N,) lumbar curve depth in mm (NaN where unmeasurable); None without masks / side view."""
    if track.masks is None or body.view != "side":
        return None
    n = body.n
    mh, mw = track.masks.shape[1:3]
    sx, sy = mw / track.width, mh / track.height
    sh = body.to_px(body.j("shoulder"))
    hp = body.to_px(body.j("hip"))
    back_dir = -float(body.facing)              # the back faces away from where the nose points
    out = np.full(n, np.nan)
    for i in range(n):
        if not body.detected[i]:
            continue
        m = track.masks[i].astype(np.float32) / 255.0
        S = np.array([sh[i, 0] * sx, sh[i, 1] * sy])
        H = np.array([hp[i, 0] * sx, hp[i, 1] * sy])
        axis = S - H
        Lax = float(np.linalg.norm(axis))
        if Lax < 8:
            continue
        u = axis / Lax
        nrm = np.array([-u[1], u[0]])
        if nrm[0] * back_dir < 0:
            nrm = -nrm
        reach = 0.8 * Lax

        def d(t: float) -> float:
            return _edge_distance(m, H + t * axis, nrm, reach)

        d0, d1 = d(SACRAL_T), d(UPPER_T)
        if np.isnan(d0) or np.isnan(d1):
            continue
        vals = []
        for t in LUMBAR_T:
            dl = d(t)
            if np.isnan(dl):
                continue
            chord = d0 + (d1 - d0) * (t - SACRAL_T) / (UPPER_T - SACRAL_T)
            vals.append(chord - dl)
        if vals:
            px_video = float(np.mean(vals)) / ((sx + sy) / 2)
            out[i] = px_video * body.calib.cm_per_px * 10.0
    ok = np.isfinite(out)
    if ok.sum() < 0.5 * n:
        return None
    idx = np.arange(n)
    out = np.interp(idx, idx[ok], out[ok])
    out = medfilt(out, odd_window(body.fps, 0.2, minimum=3))
    return savgol(out, odd_window(body.fps, 0.3), 2)
