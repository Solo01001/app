"""Step 2: raw landmarks -> a smoothed body model in centimetres.

* picks the side of the body that faces the camera,
* detects the camera view (side vs. front/back),
* fills tracking gaps and smooths every landmark (Savitzky-Golay, NumPy),
* converts pixels to centimetres from body proportions (segment lengths as a
  fraction of standing height, after Winter / Drillis & Contini).

Coordinates are (x, y) in cm with **y pointing up** and the origin at the
bottom-left corner of the frame, so "height" reads naturally.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landmarks import IDX, SIDE_PROBE
from .pose import PoseTrack
from .signal import fill_gaps, medfilt, odd_window, savgol

# segment -> (joint a, joint b, length as a fraction of standing height)
SEGMENTS = {
    "upper_arm": ("shoulder", "elbow", 0.186),
    "forearm": ("elbow", "wrist", 0.146),
    "thigh": ("hip", "knee", 0.245),
    "shank": ("knee", "ankle", 0.246),
    "trunk": ("shoulder", "hip", 0.288),
}
DEFAULT_HEIGHT_CM = 175.0
VIS_OK = 0.5


@dataclass
class Calibration:
    cm_per_px: float
    height_cm: float
    height_assumed: bool
    segments: dict = field(default_factory=dict)   # name -> {"px": .., "cm": .., "cm_per_px": .., "used": bool}


@dataclass
class Body:
    fps: float
    width: int
    height: int
    P: np.ndarray            # (N, 33, 2) smoothed positions, cm, y-up
    V: np.ndarray            # (N, 33, 2) velocities, cm/s
    vis: np.ndarray          # (N, 33)
    detected: np.ndarray     # (N,)
    side: str                # camera-facing side: "left" | "right"
    view: str                # "side" | "front"
    facing: int              # +1 if the lifter's nose points to +x (right of frame), else -1
    calib: Calibration
    shoulder_ratio: float    # shoulder width / trunk length in the image (view heuristic)

    @property
    def n(self) -> int:
        return self.P.shape[0]

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.fps

    def p(self, name: str) -> np.ndarray:
        return self.P[:, IDX[name]]

    def v(self, name: str) -> np.ndarray:
        return self.V[:, IDX[name]]

    def j(self, joint: str, side: str | None = None) -> np.ndarray:
        """Joint on the camera-facing side, e.g. j("elbow")."""
        return self.p(f"{side or self.side}_{joint}")

    def mid(self, joint: str) -> np.ndarray:
        return 0.5 * (self.p(f"left_{joint}") + self.p(f"right_{joint}"))

    def jvis(self, joint: str, side: str | None = None) -> np.ndarray:
        return self.vis[:, IDX[f"{side or self.side}_{joint}"]]

    def to_px(self, pts_cm: np.ndarray) -> np.ndarray:
        """cm (y-up) -> pixel coordinates (y-down) for drawing."""
        pts = np.asarray(pts_cm, float)
        out = pts / self.calib.cm_per_px
        out[..., 1] = self.height - out[..., 1]
        return out


def _choose_side(track: PoseTrack) -> str:
    ok = track.detected
    if not ok.any():
        return "left"
    score = {}
    for s in ("left", "right"):
        ids = [IDX[f"{s}_{j}"] for j in SIDE_PROBE]
        score[s] = float(np.nanmean(track.vis[ok][:, ids]))
    if abs(score["left"] - score["right"]) > 0.03:
        return max(score, key=score.get)
    # tie-break with MediaPipe depth: smaller z = closer to the camera
    zl = np.nanmean(track.lm[ok][:, [IDX[f"left_{j}"] for j in SIDE_PROBE], 2])
    zr = np.nanmean(track.lm[ok][:, [IDX[f"right_{j}"] for j in SIDE_PROBE], 2])
    return "left" if zl < zr else "right"


def _shoulder_ratio(px: np.ndarray, ok: np.ndarray) -> float:
    if not ok.any():
        return 0.0
    sw = np.linalg.norm(px[ok, IDX["left_shoulder"]] - px[ok, IDX["right_shoulder"]], axis=1)
    sh = 0.5 * (px[ok, IDX["left_shoulder"]] + px[ok, IDX["right_shoulder"]])
    hp = 0.5 * (px[ok, IDX["left_hip"]] + px[ok, IDX["right_hip"]])
    trunk = np.linalg.norm(sh - hp, axis=1)
    r = sw / np.maximum(trunk, 1e-6)
    return float(np.nanmedian(r))


def calibrate(px: np.ndarray, vis: np.ndarray, ok: np.ndarray, side: str,
              height_cm: float | None) -> Calibration:
    H = height_cm or DEFAULT_HEIGHT_CM
    segs = {}
    for name, (a, b, ratio) in SEGMENTS.items():
        ia, ib = IDX[f"{side}_{a}"], IDX[f"{side}_{b}"]
        good = ok & (vis[:, ia] >= VIS_OK) & (vis[:, ib] >= VIS_OK)
        if good.sum() < max(5, 0.2 * len(ok)):
            continue
        L = np.linalg.norm(px[good, ia] - px[good, ib], axis=1)
        # foreshortening only ever shortens a segment, so use a high percentile
        L_px = float(np.percentile(L, 90))
        if L_px < 5:
            continue
        cm = ratio * H
        segs[name] = {"px": round(L_px, 1), "cm": round(cm, 1), "cm_per_px": cm / L_px, "used": False}
    if not segs:
        # fall back: assume the person spans ~60 % of the frame height
        span = np.nanpercentile(px[ok][..., 1], 98) - np.nanpercentile(px[ok][..., 1], 2) if ok.any() else 1
        return Calibration(cm_per_px=H / max(span, 1.0), height_cm=H,
                           height_assumed=height_cm is None, segments={})
    scales = np.array([s["cm_per_px"] for s in segs.values()])
    smin = scales.min()
    keep = scales <= 1.25 * smin
    for (name, s), k in zip(segs.items(), keep):
        s["used"] = bool(k)
        s["cm_per_px"] = round(s["cm_per_px"], 4)
    return Calibration(cm_per_px=float(np.median(scales[keep])), height_cm=H,
                       height_assumed=height_cm is None, segments=segs)


def build_body(track: PoseTrack, height_cm: float | None = None,
               smooth_s: float = 0.2, view: str | None = None) -> Body:
    ok = track.detected.copy()
    px = track.lm[..., :2].astype(float)
    vis = track.vis.astype(float)

    # 1) fill gaps per landmark (frames without a pose / very low visibility)
    filled = np.empty_like(px)
    for j in range(px.shape[1]):
        valid = ok & (vis[:, j] >= 0.3)
        if valid.sum() < 0.3 * max(ok.sum(), 1):
            valid = ok
        filled[:, j] = fill_gaps(px[:, j], valid)
    filled = np.nan_to_num(filled, nan=0.0)

    side = _choose_side(track)
    ratio = _shoulder_ratio(filled, ok)
    if view is None:
        view = "side" if ratio < 0.45 else "front"
    calib = calibrate(filled, vis, ok, side, height_cm)

    # 2) kill single-frame spikes (running median), smooth (Savitzky-Golay) in
    #    pixel space, then convert to cm with y up
    filled = medfilt(filled, odd_window(track.fps, 0.12, minimum=3))
    win = odd_window(track.fps, smooth_s)
    sm = savgol(filled, win, 2)
    vel = savgol(filled, win, 2, deriv=1, dt=1.0 / track.fps)
    s = calib.cm_per_px
    P = np.empty_like(sm)
    P[..., 0] = sm[..., 0] * s
    P[..., 1] = (track.height - sm[..., 1]) * s
    V = np.empty_like(vel)
    V[..., 0] = vel[..., 0] * s
    V[..., 1] = -vel[..., 1] * s

    # facing: nose in front of the ears
    ear_mid = 0.5 * (P[:, IDX["left_ear"]] + P[:, IDX["right_ear"]])
    dx = P[ok, IDX["nose"], 0] - ear_mid[ok, 0]
    facing = 1 if (np.nanmedian(dx) if len(dx) else 1) >= 0 else -1

    return Body(fps=track.fps, width=track.width, height=track.height, P=P, V=V, vis=vis,
                detected=ok, side=side, view=view, facing=facing, calib=calib,
                shoulder_ratio=ratio)


# ---------------------------------------------------------------- geometry

def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees (vectorised over leading axes)."""
    ba = np.asarray(a, float) - b
    bc = np.asarray(c, float) - b
    cos = (ba * bc).sum(-1) / np.maximum(np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def angle_from_vertical(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Unsigned angle (deg) between segment bottom->top and the vertical."""
    d = np.asarray(top, float) - bottom
    return np.degrees(np.arctan2(np.abs(d[..., 0]), d[..., 1]))


def signed_lean(top: np.ndarray, bottom: np.ndarray, facing: int) -> np.ndarray:
    """Signed angle (deg) of segment bottom->top from vertical; + = leaning forward."""
    d = np.asarray(top, float) - bottom
    return np.degrees(np.arctan2(d[..., 0] * facing, d[..., 1]))


def midfoot(body: Body, side: str | None = None) -> tuple[np.ndarray, bool]:
    """Mid-foot x/y. If the toes are not visible (feet cut off by the frame),
    estimate from ankle and heel, as the original build did."""
    side = side or body.side
    heel, toe, ankle = body.j("heel", side), body.j("foot_index", side), body.j("ankle", side)
    toe_vis = float(np.median(body.jvis("foot_index", side)))
    if toe_vis >= VIS_OK:
        return 0.5 * (heel + toe), False
    # foot points forward of the heel; midfoot ~ 1.2 x (ankle - heel) ahead of the heel along x
    est = heel.copy()
    est[:, 0] = heel[:, 0] + body.facing * 1.2 * np.abs(ankle[:, 0] - heel[:, 0]) + body.facing * 4.0
    est[:, 1] = heel[:, 1]
    return est, True
