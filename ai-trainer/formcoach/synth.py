"""A synthetic lifter that replays the set from the original demo.

`push_press()` builds a side-view push press, 3 reps in ~15 s, with the same
numbers the original analysis reported: knee dip 130 / 131 / 128°, elbows
166-167° at lockout, torso tipping 5 / 2 / 4° in the dip, 3-4° lean-back at the
top, lowering 1.0 / 0.8 / 0.8 s and a ~20% drop in peak speed by rep 3. It
returns a PoseTrack (33 landmarks + a body mask) and the video frames of a
simple silhouette, so the whole pipeline (analysis, render, report) can be run
and tested without a camera, a model or anybody's footage.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .landmarks import IDX
from .pose import MASK_MAX_SIDE, PoseTrack


@dataclass
class RepSpec:
    dip_knee: float = 130.0       # knee angle at the bottom of the dip
    dip_lean: float = 5.0         # torso tip forward in the dip (deg)
    elbow_top: float = 166.0      # elbow angle at lockout
    arm_top: float = 2.0          # arm from vertical at lockout (+ = forward)
    lean_top: float = 4.0         # torso lean-back at lockout (deg)
    rack_forearm: float = -2.0    # forearm from vertical in the rack (+ = wrist forward)
    arch_top_mm: float = -6.0     # low-back curve at the top vs the start (mm)
    press_s: float = 0.85
    hold_s: float = 0.35
    lower_s: float = 1.0


ORIGINAL_SET = [
    RepSpec(130, 5.0, 166, 2.0, 4.0, -2.0, -6.0, 0.85, 0.35, 1.0),
    RepSpec(131, 2.0, 167, 4.0, 3.0, 7.0, -4.0, 1.07, 0.35, 0.8),
    RepSpec(128, 4.0, 166, 1.0, 4.0, 4.0, 1.0, 1.06, 0.35, 0.8),
]


def ease(p):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(p, 0.0, 1.0))


def _ik(shoulder, target, l1, l2, hint):
    d = float(np.linalg.norm(target - shoulder))
    d = min(max(d, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-6)
    u = (target - shoulder) / max(np.linalg.norm(target - shoulder), 1e-9)
    a = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    h = np.sqrt(max(l1 ** 2 - a ** 2, 0.0))
    base = shoulder + a * u
    perp = np.array([-u[1], u[0]])
    e1, e2 = base + h * perp, base - h * perp
    elbow = e1 if np.dot(e1 - shoulder, hint) > np.dot(e2 - shoulder, hint) else e2
    return elbow, shoulder + d * u


def _wrist_for(elbow_deg, l1, l2):
    """Shoulder->wrist distance for a given elbow angle."""
    return np.sqrt(l1 ** 2 + l2 ** 2 - 2 * l1 * l2 * np.cos(np.radians(elbow_deg)))


def push_press(fps: float = 30.0, height_cm: float = 178.0, px_per_cm: float = 4.0, size=(720, 960),
               reps: list[RepSpec] | None = None, lead_s: float = 1.0, rest_s: float = 1.6,
               tail_s: float = 1.2, render: bool = True, noise_px: float = 0.0, seed: int = 0):
    """Return (PoseTrack, frames or None). Coordinates: cm, y up, lifter faces +x."""
    reps = reps or ORIGINAL_SET
    rng = np.random.default_rng(seed)
    H = height_cm
    shank, thigh, trunk = 0.246 * H, 0.245 * H, 0.288 * H
    upper, fore = 0.186 * H, 0.146 * H
    W, Hpx = size
    ankle = np.array([W / px_per_cm * 0.42, 9.0])
    heel = ankle + np.array([-7.0, -7.0])
    toe = ankle + np.array([16.0, -8.0])

    # ---- timeline of joint parameters
    frames: list[dict] = []

    def add(n_s, fn):
        n = max(1, int(round(n_s * fps)))
        for k in range(n):
            frames.append(fn((k + 1) / n))

    state = {"knee": 179.0, "lean": 0.0, "bar": None, "arch": 0.0, "forearm": reps[0].rack_forearm}
    REL_RACK = None

    def rack_rel(forearm):
        # bar relative to the shoulder in the rack: forearm ~vertical under the bar, elbow in front
        dx = 9.0
        rel = np.array([dx, fore - np.sqrt(max(upper ** 2 - dx ** 2, 1.0))])
        rel[0] += fore * np.sin(np.radians(forearm))
        return rel

    def top_rel(spec):
        d = _wrist_for(spec.elbow_top, upper, fore)
        a = np.radians(spec.arm_top)
        return np.array([d * np.sin(a), d * np.cos(a)])

    def snap(**kw):
        s = dict(state)
        s.update(kw)
        return s

    add(lead_s, lambda p: snap(bar_rel=rack_rel(reps[0].rack_forearm)))
    for k, sp in enumerate(reps):
        rr = rack_rel(sp.rack_forearm)
        tr = top_rel(sp)
        # dip: knees bend, torso may tip forward
        add(0.30, lambda p, sp=sp, rr=rr: snap(knee=179 - (179 - sp.dip_knee) * ease(p),
                                                 lean=sp.dip_lean * ease(p), bar_rel=rr))
        # drive + press: legs straighten in the first 0.25 s, the bar travels to lockout over press_s
        def press(p, sp=sp, rr=rr, tr=tr):
            t = p * sp.press_s
            legs = min(1.0, t / 0.25)
            return snap(knee=sp.dip_knee + (179 - sp.dip_knee) * ease(legs),
                        lean=sp.dip_lean * (1 - ease(legs)) - sp.lean_top * ease(p),
                        bar_rel=rr + (tr - rr) * ease(p), arch=sp.arch_top_mm * ease(p))
        add(sp.press_s, press)
        add(sp.hold_s, lambda p, sp=sp, tr=tr: snap(knee=179, lean=-sp.lean_top, bar_rel=tr, arch=sp.arch_top_mm))
        nxt = rack_rel(reps[k + 1].rack_forearm) if k + 1 < len(reps) else rr
        add(sp.lower_s, lambda p, sp=sp, tr=tr, nxt=nxt: snap(knee=179, lean=-sp.lean_top * (1 - ease(p)),
                                                               bar_rel=tr + (nxt - tr) * ease(p),
                                                               arch=sp.arch_top_mm * (1 - ease(p))))
        add(rest_s if k + 1 < len(reps) else tail_s, lambda p, nxt=nxt: snap(knee=179, lean=0.0, bar_rel=nxt, arch=0.0))

    n = len(frames)
    lm = np.zeros((n, 33, 3))
    arches = np.zeros(n)
    for i, f in enumerate(frames):
        a = np.radians((180.0 - f["knee"]) / 2.0)
        knee = ankle + shank * np.array([np.sin(a), np.cos(a)])
        hip = knee + thigh * np.array([-np.sin(a), np.cos(a)])
        lean = np.radians(f["lean"])
        sh = hip + trunk * np.array([np.sin(lean), np.cos(lean)])
        bar = sh + f["bar_rel"]
        low = f["bar_rel"][1] < 0.5 * upper                      # rack: elbow hangs under the bar
        elbow, wrist = _ik(sh, bar, upper, fore, hint=np.array([0.15, -1.0]) if low else np.array([1.0, -0.3]))
        ear = sh + np.array([np.sin(lean), np.cos(lean)]) * 19 + np.array([-1.5, 0])
        P = {"shoulder": sh, "elbow": elbow, "wrist": wrist, "index": wrist + np.array([2.0, 1.0]),
             "pinky": wrist + np.array([1.0, 1.0]), "thumb": wrist + np.array([2.0, 0.0]), "hip": hip,
             "knee": knee, "ankle": ankle, "heel": heel, "foot_index": toe, "ear": ear}
        for side, dx in (("left", 0.0), ("right", -1.5)):
            for j, p in P.items():
                lm[i, IDX[f"{side}_{j}"], :2] = p + np.array([dx, 0.0])
        nose = ear + np.array([10.0, -2.0])
        lm[i, IDX["nose"], :2] = nose
        for j in ("left_eye", "right_eye", "left_eye_inner", "right_eye_inner", "left_eye_outer",
                  "right_eye_outer"):
            lm[i, IDX[j], :2] = ear + np.array([7.0, 1.0])
        for j in ("mouth_left", "mouth_right"):
            lm[i, IDX[j], :2] = ear + np.array([8.0, -5.0])
        arches[i] = f["arch"]

    vis = np.full((n, 33), 0.99)
    vis[:, [IDX[k] for k in IDX if k.startswith("right_")]] = 0.55
    px = lm.copy()
    px[..., 0] = lm[..., 0] * px_per_cm
    px[..., 1] = Hpx - lm[..., 1] * px_per_cm
    if noise_px:
        px[..., :2] += rng.normal(0, noise_px, px[..., :2].shape)

    masks, out_frames = [], [] if render else None
    for i in range(n):
        sil = _silhouette(px[i], arches[i], px_per_cm, (Hpx, W))
        s = min(1.0, MASK_MAX_SIDE / max(W, Hpx))
        masks.append(cv2.resize(sil, (round(W * s), round(Hpx * s)), interpolation=cv2.INTER_AREA))
        if render:
            out_frames.append(_frame(px[i], sil, px_per_cm, (Hpx, W)))
    track = PoseTrack(fps=fps, width=W, height=Hpx, lm=px.astype(np.float32), vis=vis.astype(np.float32),
                      world=np.zeros_like(px, dtype=np.float32), detected=np.ones(n, bool),
                      masks=np.stack(masks))
    return track, out_frames


# ---------------------------------------------------------------- drawing

def _pt(p, s=2):
    return (int(round(p[0] * s)), int(round(p[1] * s)))


def _silhouette(p: np.ndarray, arch_mm: float, ppc: float, hw) -> np.ndarray:
    """Anti-aliased body mask (uint8). The low back is drawn with a lumbar curve of 25 mm + arch_mm."""
    S = 2  # draw at 2x, then downsample = anti-aliasing
    h, w = hw
    m = np.zeros((h * S, w * S), np.uint8)
    J = {k: p[IDX[f"left_{k}"], :2] for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel",
                                               "foot_index", "ear")}
    th = lambda cm: max(1, int(round(cm * ppc * S)))  # noqa: E731
    # torso: polygon from back and front contours along hip->shoulder
    Hh, Sh = J["hip"], J["shoulder"]
    ax = Sh - Hh
    L = np.linalg.norm(ax)
    u = ax / L
    nrm = np.array([-u[1], u[0]])               # image coords (y down): points to the lifter's back for +x facing
    if nrm[0] > 0:
        nrm = -nrm
    ts = np.linspace(-0.08, 1.05, 40)
    back, front = [], []
    for t in ts:
        base = Hh + t * ax
        depth_cm = 11.5 + 1.5 * np.clip(t - 0.6, 0, 1) * 2.0
        lumbar = (2.5 + arch_mm / 10.0) * np.exp(-((t - 0.30) / 0.13) ** 2)
        back.append(base + nrm * (depth_cm - lumbar) * ppc)
        front.append(base - nrm * (12.5 - 2.0 * np.exp(-((t - 0.55) / 0.2) ** 2)) * ppc)
    poly = np.array(back + front[::-1]) * S
    cv2.fillPoly(m, [poly.astype(np.int32)], 255, cv2.LINE_AA)
    cv2.line(m, _pt(J["hip"], S), _pt(J["knee"], S), 255, th(15), cv2.LINE_AA)
    cv2.line(m, _pt(J["knee"], S), _pt(J["ankle"], S), 255, th(11), cv2.LINE_AA)
    cv2.line(m, _pt(J["heel"], S), _pt(J["foot_index"], S), 255, th(7), cv2.LINE_AA)
    cv2.line(m, _pt(J["shoulder"], S), _pt(J["elbow"], S), 255, th(10), cv2.LINE_AA)
    cv2.line(m, _pt(J["elbow"], S), _pt(J["wrist"], S), 255, th(8), cv2.LINE_AA)
    cv2.circle(m, _pt(J["ear"], S), th(11), 255, -1, cv2.LINE_AA)
    cv2.line(m, _pt(J["shoulder"], S), _pt(J["ear"], S), 255, th(11), cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def _frame(p: np.ndarray, sil: np.ndarray, ppc: float, hw) -> np.ndarray:
    h, w = hw
    y = np.linspace(0, 1, h)[:, None, None]
    bg = (np.array([38, 34, 30]) * (1 - y) + np.array([20, 18, 16]) * y).astype(np.float32)
    img = np.broadcast_to(bg, (h, w, 3)).copy()
    floor = int(h - 2 * ppc)
    img[floor:] = (54, 52, 50)
    cv2.line(img, (0, floor), (w, floor), (90, 88, 86), 2)
    for x in range(40, w, 160):                       # wall panels
        cv2.line(img, (x, 0), (x, floor), (44, 40, 36), 1)
    a = (sil.astype(np.float32) / 255.0)[..., None]
    body = np.array([92, 98, 110], np.float32)
    img = img * (1 - a) + body * a
    wrist = p[IDX["left_wrist"], :2]
    cv2.circle(img, (int(wrist[0]), int(wrist[1])), int(22.5 * ppc), (60, 60, 200), 3, cv2.LINE_AA)   # plate
    cv2.circle(img, (int(wrist[0]), int(wrist[1])), int(3 * ppc), (180, 180, 180), -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)
