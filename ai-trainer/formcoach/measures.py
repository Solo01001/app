"""Per-frame body measures shared by the exercises (all vectorised, (N,) arrays).

Side view: angles in the image plane, signed with the direction the lifter faces
(+ = forward). Front view: left/right symmetry (bar tilt, hips off the centre
line, shoulder tilt, knees vs feet width).
"""
from __future__ import annotations

import numpy as np

from .body import Body, angle, midfoot, signed_lean


def joint(body: Body, a: str, b: str, c: str, side: str | None = None) -> np.ndarray:
    return angle(body.j(a, side), body.j(b, side), body.j(c, side))


def elbow(body: Body, side: str | None = None) -> np.ndarray:
    return joint(body, "shoulder", "elbow", "wrist", side)


def knee(body: Body, side: str | None = None) -> np.ndarray:
    return joint(body, "hip", "knee", "ankle", side)


def hip(body: Body, side: str | None = None) -> np.ndarray:
    return joint(body, "shoulder", "hip", "knee", side)


def torso_lean(body: Body) -> np.ndarray:
    """Torso from vertical, + = leaning forward (toward where the lifter faces)."""
    return signed_lean(body.j("shoulder"), body.j("hip"), body.facing)


def torso_back(body: Body) -> np.ndarray:
    """Torso lean-back angle, + = leaning back."""
    return -torso_lean(body)


def from_vertical_signed(top: np.ndarray, bottom: np.ndarray, facing: int) -> np.ndarray:
    """Angle of bottom->top from vertical; + = top is forward of bottom."""
    d = np.asarray(top, float) - bottom
    return np.degrees(np.arctan2(d[..., 0] * facing, np.abs(d[..., 1])))


def forearm(body: Body, side: str | None = None) -> np.ndarray:
    """Forearm (elbow->wrist) from vertical, + = wrist forward of the elbow."""
    return from_vertical_signed(body.j("wrist", side), body.j("elbow", side), body.facing)


def arm(body: Body, side: str | None = None) -> np.ndarray:
    """Whole arm (shoulder->wrist) from vertical, + = wrist forward of the shoulder."""
    return from_vertical_signed(body.j("wrist", side), body.j("shoulder", side), body.facing)


def bar_vs_midfoot(body: Body, bar: np.ndarray) -> np.ndarray:
    """Bar horizontal offset from mid-foot, + = in front, - = behind."""
    mf, _ = midfoot(body)
    return (bar[:, 0] - mf[:, 0]) * body.facing


# ---------------------------------------------------------------- front view

def _line_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tilt (deg) of the line a-b from horizontal, signed (+ = b higher), within ±90."""
    d = b - a
    d = np.where(d[:, :1] < 0, -d, d)          # always left -> right
    return np.degrees(np.arctan2(d[:, 1], np.maximum(np.abs(d[:, 0]), 1e-6)))


def bar_tilt(body: Body, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return _line_angle(left, right)


def shoulder_tilt(body: Body) -> np.ndarray:
    return _line_angle(body.j("shoulder", "left"), body.j("shoulder", "right"))


def feet_centre_x(body: Body) -> np.ndarray:
    pts = [body.j(j, s)[:, 0] for s in ("left", "right") for j in ("ankle", "heel", "foot_index")]
    return np.mean(np.stack(pts), axis=0)


def hips_off_centre(body: Body) -> np.ndarray:
    return body.mid("hip")[:, 0] - feet_centre_x(body)


def knees_vs_feet(body: Body) -> np.ndarray:
    """Knee width minus ankle width (cm). Negative = knees inside the feet (caving in)."""
    kw = np.abs(body.j("knee", "left")[:, 0] - body.j("knee", "right")[:, 0])
    aw = np.abs(body.j("ankle", "left")[:, 0] - body.j("ankle", "right")[:, 0])
    return kw - aw
