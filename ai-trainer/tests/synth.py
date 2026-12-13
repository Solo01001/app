"""Synthetic lifter with known geometry, so the pipeline can be tested without a model.

Builds a PoseTrack (33 landmarks in pixels) of a bench press filmed exactly
side-on: shoulder, hip, legs fixed, the bar following a scripted path and the
arm solved with 2-link inverse kinematics. Everything is in cm first and then
projected with a known px/cm scale, so tests can check that the pipeline
recovers the scale, the tempo, the reps and the joint angles.
"""
from __future__ import annotations

import numpy as np

from formcoach.landmarks import IDX
from formcoach.pose import PoseTrack

H_CM = 180.0
PX_PER_CM = 4.0
W, H = 960, 540


def _ik(shoulder, target, l1, l2, elbow_hint):
    d = np.linalg.norm(target - shoulder)
    d = min(d, l1 + l2 - 1e-6)
    a = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(max(l1 ** 2 - a ** 2, 0.0))
    u = (target - shoulder) / np.linalg.norm(target - shoulder)
    base = shoulder + a * u
    perp = np.array([-u[1], u[0]])
    e1, e2 = base + h * perp, base - h * perp
    elbow = e1 if np.dot(e1 - shoulder, elbow_hint) > np.dot(e2 - shoulder, elbow_hint) else e2
    wrist = shoulder + d * u
    return elbow, wrist


def ease(p):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(p, 0, 1))


def bench_track(fps=30.0, reps=((1.2, 0.2, 0.9), (1.2, 0.2, 0.9), (1.2, 0.2, 1.3)),
                touch_frac=0.30, top_gap=0.1, lead_s=1.0, rest_s=0.8, noise_px=0.0, seed=0,
                hip_lift_cm=0.0) -> PoseTrack:
    """reps: (eccentric s, pause s, concentric s). top_gap: cm the arm is short of fully straight."""
    rng = np.random.default_rng(seed)
    upper, fore = 0.186 * H_CM, 0.146 * H_CM
    trunk, thigh, shank = 0.288 * H_CM, 0.245 * H_CM, 0.246 * H_CM
    S = np.array([150.0, 70.0])                     # shoulder joint, lying, head toward +x
    Hp = S - np.array([trunk, 0.0])                 # hip
    K = Hp + np.array([-0.85 * thigh, -np.sqrt(1 - 0.85 ** 2) * thigh])
    A = K + np.array([-0.2 * shank, -np.sqrt(1 - 0.2 ** 2) * shank])
    top = S + np.array([0.0, upper + fore - top_gap])
    # bottom: bar height chosen so the forearm is vertical (wrists stacked over elbows)
    dx = touch_frac * trunk
    bottom = S + np.array([-dx, fore - np.sqrt(max(upper ** 2 - dx ** 2, 1.0)) + 0.5])

    # bar timeline
    pts = []
    def hold(p, s):
        pts.extend([p] * int(round(s * fps)))
    def move(p0, p1, s):
        n = int(round(s * fps))
        for k in range(n):
            e = ease((k + 1) / n)
            pts.append(p0 + (p1 - p0) * e)
    hold(top, lead_s)
    for ecc, pause, con in reps:
        move(top, bottom, ecc)
        hold(bottom, pause)
        move(bottom, top, con)
        hold(top, rest_s)
    bar = np.array(pts)
    n = len(bar)

    lm = np.zeros((n, 33, 3))
    vis = np.full((n, 33), 0.99)
    for i in range(n):
        lift = hip_lift_cm * max(0.0, (top[1] - bar[i, 1]) / (top[1] - bottom[1])) if hip_lift_cm else 0.0
        hip = Hp + np.array([0.0, lift])
        elbow, wrist = _ik(S, bar[i], upper, fore, elbow_hint=np.array([-1.0, -1.0]))
        P = {"shoulder": S, "elbow": elbow, "wrist": wrist, "index": wrist, "pinky": wrist, "thumb": wrist,
             "hip": hip, "knee": K, "ankle": A, "heel": A + np.array([-4.0, -2.0]),
             "foot_index": A + np.array([12.0, -4.0]), "ear": S + np.array([18.0, 4.0])}
        for side, dz in (("left", 0.0), ("right", 0.0)):
            for j, p in P.items():
                lm[i, IDX[f"{side}_{j}"], :2] = p
        lm[i, IDX["nose"], :2] = S + np.array([24.0, 10.0])
        for j in ("left_eye", "right_eye", "left_eye_inner", "right_eye_inner", "left_eye_outer",
                  "right_eye_outer", "mouth_left", "mouth_right"):
            lm[i, IDX[j], :2] = S + np.array([22.0, 8.0])
    vis[:, [IDX[k] for k in IDX if k.startswith("right_")]] = 0.6   # far side less visible
    # cm (y up) -> px (y down)
    px = lm.copy()
    px[..., 0] = lm[..., 0] * PX_PER_CM
    px[..., 1] = H - lm[..., 1] * PX_PER_CM
    if noise_px:
        px[..., :2] += rng.normal(0, noise_px, px[..., :2].shape)
    return PoseTrack(fps=fps, width=W, height=H, lm=px.astype(np.float32), vis=vis.astype(np.float32),
                     world=np.zeros_like(px, dtype=np.float32), detected=np.ones(n, bool), masks=None)
