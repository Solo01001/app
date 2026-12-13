"""Step 1 of the pipeline: video -> 33 body landmarks per frame (+ body mask).

Uses MediaPipe Pose Landmarker *Heavy* in VIDEO mode, the same model the
original build used. The result is a `PoseTrack`: plain NumPy arrays that the
rest of the pipeline works on, cached to an .npz so a re-analysis does not need
to run the network again.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .landmarks import N_LANDMARKS

MODEL_URLS = {
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
MASK_MAX_SIDE = 640  # masks are stored downscaled (the low-back curve needs ~1 px ≈ 3-6 mm)


def cache_dir() -> Path:
    d = Path(os.environ.get("FORMCOACH_CACHE", Path.home() / ".cache" / "formcoach"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_model(variant: str = "heavy", path: str | None = None) -> str:
    """Return a local path to the .task model, downloading it on first use."""
    if path:
        return path
    dst = cache_dir() / f"pose_landmarker_{variant}.task"
    if not dst.exists():
        print(f"[formcoach] downloading pose model ({variant}) -> {dst}", file=sys.stderr)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.rename(dst)
    return str(dst)


@dataclass
class PoseTrack:
    fps: float
    width: int
    height: int
    lm: np.ndarray          # (N, 33, 3) x, y in pixels, z (MediaPipe relative depth, px-scaled)
    vis: np.ndarray         # (N, 33) visibility * presence in [0, 1]
    world: np.ndarray       # (N, 33, 3) metric world landmarks (hip-centred, metres)
    detected: np.ndarray    # (N,) bool: a pose was found in this frame
    masks: np.ndarray | None = field(default=None, repr=False)  # (N, h, w) uint8 0..255

    @property
    def n(self) -> int:
        return len(self.detected)

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.fps

    def coverage(self) -> tuple[int, int]:
        return int(self.detected.sum()), self.n

    def save(self, path: str | Path) -> None:
        kw = dict(fps=self.fps, width=self.width, height=self.height, lm=self.lm,
                  vis=self.vis, world=self.world, detected=self.detected)
        if self.masks is not None:
            kw["masks"] = self.masks
        np.savez_compressed(path, **kw)

    @classmethod
    def load(cls, path: str | Path) -> "PoseTrack":
        z = np.load(path)
        return cls(fps=float(z["fps"]), width=int(z["width"]), height=int(z["height"]),
                   lm=z["lm"], vis=z["vis"], world=z["world"], detected=z["detected"],
                   masks=z["masks"] if "masks" in z.files else None)


def video_info(path: str) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def iter_frames(path: str, max_side: int | None = None):
    """Yield BGR frames, optionally downscaled so the longest side <= max_side."""
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_side and max(frame.shape[:2]) > max_side:
                s = max_side / max(frame.shape[:2])
                frame = cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)),
                                   interpolation=cv2.INTER_AREA)
            yield frame
    finally:
        cap.release()


def track_video(path: str, model_path: str | None = None, variant: str = "heavy",
                max_side: int | None = 960, with_masks: bool = True,
                min_conf: float = 0.5, progress: bool = True) -> PoseTrack:
    """Run Pose Landmarker on every frame of the video."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    fps, n_hint, _, _ = video_info(path)
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model(variant, model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_conf,
        min_pose_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
        output_segmentation_masks=with_masks,
    )
    lms, viss, worlds, dets, masks = [], [], [], [], []
    w = h = 0
    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        for i, frame in enumerate(iter_frames(path, max_side)):
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(image, int(round(i * 1000.0 / fps)))
            lm = np.full((N_LANDMARKS, 3), np.nan, np.float32)
            vis = np.zeros(N_LANDMARKS, np.float32)
            world = np.full((N_LANDMARKS, 3), np.nan, np.float32)
            found = bool(res.pose_landmarks)
            if found:
                for j, p in enumerate(res.pose_landmarks[0]):
                    lm[j] = (p.x * w, p.y * h, p.z * w)
                    v = p.visibility if p.visibility is not None else 1.0
                    pr = p.presence if p.presence is not None else 1.0
                    vis[j] = float(v) * float(pr)
                if res.pose_world_landmarks:
                    for j, p in enumerate(res.pose_world_landmarks[0]):
                        world[j] = (p.x, p.y, p.z)
            if with_masks:
                if found and res.segmentation_masks:
                    m = res.segmentation_masks[0].numpy_view()
                    m = (np.clip(m, 0, 1) * 255).astype(np.uint8)
                    if m.ndim == 3:
                        m = m[..., 0]
                else:
                    m = np.zeros((h, w), np.uint8)
                s = min(1.0, MASK_MAX_SIDE / max(h, w))
                masks.append(cv2.resize(m, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA))
            lms.append(lm); viss.append(vis); worlds.append(world); dets.append(found)
            if progress and (i % 30 == 0):
                print(f"\r[formcoach] pose {i + 1}/{n_hint or '?'} frames", end="", file=sys.stderr)
    if progress:
        print(f"\r[formcoach] pose {len(dets)}/{len(dets)} frames, "
              f"detected in {sum(dets)}", file=sys.stderr)
    if not dets:
        raise RuntimeError(f"no frames could be read from {path}")
    return PoseTrack(fps=float(fps), width=w, height=h, lm=np.stack(lms), vis=np.stack(viss),
                     world=np.stack(worlds), detected=np.array(dets),
                     masks=np.stack(masks) if with_masks else None)
