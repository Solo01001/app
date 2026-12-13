"""Step 5: draw the analysis onto the video (OpenCV + Pillow) and encode with FFmpeg.

Left: the original footage with the body mask, skeleton, joint angles and the
bar path (coloured by bar speed). Right: a live panel with rep counter, phase,
bar speed, a bar-height chart, per-rep velocity bars and the checklist of the
last finished rep, which fills in as each rep ends. The video ends on a
summary card with the grade per rep and the top fixes.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyze import Analysis
from .exercises.base import tr
from .landmarks import CONNECTIONS, IDX
from .pose import iter_frames
from .reps import phase_at

PANEL_W = 460
BG = (16, 18, 24)
FG = (235, 238, 245)
MUTED = (140, 147, 163)
ACCENT = (255, 153, 51)        # RGB
OK, WARN, FAIL, INFO = (46, 204, 113), (241, 196, 15), (231, 76, 60), (93, 173, 226)
STATUS_COLOR = {"ok": OK, "warn": WARN, "fail": FAIL, "info": INFO, "na": MUTED}
STATUS_ICON = {"ok": "✓", "warn": "!", "fail": "✗", "info": "i", "na": "–"}
PHASE_COLOR = {"away": (93, 173, 226), "hold": (241, 196, 15), "back": (46, 204, 113), "rest": (140, 147, 163)}

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts",
             "C:/Windows/Fonts"]

T = {
    "en": {"rep": "REP", "speed": "BAR SPEED", "height": "BAR HEIGHT vs SHOULDERS, cm", "vel": "REP VELOCITY",
           "checks": "CHECKS · REP", "wait": "Checks appear as each rep ends", "loss": "velocity loss",
           "summary": "SET SUMMARY", "fixes": "TOP FIXES", "grade": "grade", "none": "Clean set. Nothing to fix.",
           "tracked": "tracked", "frames": "frames", "ms": "m/s", "matrix": "EVERY REP, EVERY CHECK"},
    "uk": {"rep": "ПОВТ.", "speed": "ШВИДКІСТЬ ШТАНГИ", "height": "ВИСОТА ШТАНГИ ВІДНОСНО ПЛЕЧЕЙ, см",
           "vel": "ШВИДКІСТЬ ПОВТОРЕНЬ", "checks": "ПЕРЕВІРКИ · ПОВТ.", "wait": "Перевірки з'являться після кожного повторення",
           "loss": "втрата швидкості", "summary": "ПІДСУМОК ПІДХОДУ", "fixes": "ЩО ВИПРАВИТИ",
           "grade": "оцінка", "none": "Чистий підхід. Виправляти нічого.", "tracked": "відстежено",
           "frames": "кадрів", "ms": "м/с", "matrix": "КОЖНЕ ПОВТОРЕННЯ, КОЖНА ПЕРЕВІРКА"},
}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in FONT_DIRS:
        p = Path(d) / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


class Fonts:
    def __init__(self, scale: float = 1.0):
        s = lambda v: max(9, int(round(v * scale)))  # noqa: E731
        self.xs, self.sm, self.md = _font(s(13)), _font(s(15)), _font(s(18))
        self.mdb, self.lg, self.xl = _font(s(18), True), _font(s(28), True), _font(s(40), True)
        self.label = _font(s(15), True)


def _fit(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int, max_lines: int = 3) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = _fit(draw, lines[-1] + " …", font, width)
    return lines


def _speed_color(v: float, vmax: float) -> tuple[int, int, int]:
    x = int(np.clip(abs(v) / max(vmax, 1e-6), 0, 1) * 255)
    c = cv2.applyColorMap(np.array([[x]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])      # BGR


class Renderer:
    def __init__(self, a: Analysis, out_h: int = 720):
        self.a = a
        self.lang = a.lang if a.lang in T else "en"
        self.t = T[self.lang]
        b = a.body
        self.scale = out_h / b.height          # small videos are upscaled so the panel stays readable
        self.vh = int(round(b.height * self.scale))
        self.vw = int(round(b.width * self.scale))
        self.pw = PANEL_W
        self.H, self.W = self.vh, self.vw + self.pw
        self.f = Fonts(max(0.75, min(1.2, self.vh / 720)))
        # pixel-space positions for drawing (smoothed, back from cm)
        self.px = b.to_px(b.P) * self.scale                 # (N, 33, 2)
        self.bar_px = b.to_px(a.bar) * self.scale           # (N, 2)
        self.vmax = float(np.percentile(np.abs(a.bar_v[:, 1]), 98)) if b.n else 1.0
        self.done_at = {r.end: i for i, r in enumerate(a.reps)}
        self.accent_ids = self._accent_ids()
        self.angle_joints = self._angle_joints()

    # ------------------------------------------------------------ helpers
    def _accent_ids(self) -> set[int]:
        b = self.a.body
        sides = ("left", "right") if b.view == "front" else (b.side,)
        return {IDX[f"{s}_{j}"] for s in sides for j in
                ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index")}

    def _angle_joints(self) -> list[tuple[str, str, str, str]]:
        b, ex = self.a.body, self.a.ex.key
        sides = ("left", "right") if b.view == "front" else (b.side,)
        out = []
        for s in sides:
            out.append((f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist", "elbow"))
            if ex in ("squat", "deadlift", "ohp"):
                out.append((f"{s}_hip", f"{s}_knee", f"{s}_ankle", "knee"))
                out.append((f"{s}_shoulder", f"{s}_hip", f"{s}_knee", "hip"))
        return out

    # ------------------------------------------------------------ video layer
    def draw_video(self, frame: np.ndarray, i: int) -> tuple[np.ndarray, list]:
        a, b = self.a, self.a.body
        if self.scale != 1.0:
            frame = cv2.resize(frame, (self.vw, self.vh), interpolation=cv2.INTER_AREA)
        img = frame.copy()
        labels = []
        # body mask
        if a.track.masks is not None and i < len(a.track.masks):
            m = cv2.resize(a.track.masks[i], (self.vw, self.vh), interpolation=cv2.INTER_LINEAR)
            mf = (m.astype(np.float32) / 255.0)[..., None]
            tint = np.zeros_like(img)
            tint[:] = (180, 120, 30)
            img = (img * (1 - 0.30 * mf) + tint * 0.30 * mf).astype(np.uint8)
            cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (230, 180, 80), 1, cv2.LINE_AA)
        if not b.detected[i]:
            return img, labels
        p = self.px[i]
        lw = max(2, int(round(3 * self.vh / 720)))
        for s, e in CONNECTIONS:
            hot = s in self.accent_ids and e in self.accent_ids
            col = (51, 153, 255) if hot else (225, 225, 225)
            cv2.line(img, tuple(np.int32(p[s])), tuple(np.int32(p[e])), col, lw if hot else 1, cv2.LINE_AA)
        for k in self.accent_ids:
            cv2.circle(img, tuple(np.int32(p[k])), lw + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.int32(p[k])), lw + 2, (51, 153, 255), 1, cv2.LINE_AA)
        # joint angles
        P = b.P[i]
        for ja, jb, jc, _ in self.angle_joints:
            va, vb, vc = P[IDX[ja]], P[IDX[jb]], P[IDX[jc]]
            u, w = va - vb, vc - vb
            ang = np.degrees(np.arccos(np.clip(np.dot(u, w) / max(np.linalg.norm(u) * np.linalg.norm(w), 1e-9), -1, 1)))
            labels.append(("angle", p[IDX[jb]], f"{ang:.0f}°"))
        # bar path: whole set faint, last 2.5 s coloured by speed
        trail = int(2.5 * b.fps)
        pts = self.bar_px[: i + 1]
        if len(pts) > 1:
            cv2.polylines(img, [np.int32(pts)], False, (120, 120, 120), 1, cv2.LINE_AA)
            for k in range(max(1, i - trail), i + 1):
                col = _speed_color(a.bar_v[k, 1], self.vmax)
                cv2.line(img, tuple(np.int32(pts[k - 1])), tuple(np.int32(pts[k])), col, lw + 1, cv2.LINE_AA)
        bp = tuple(np.int32(self.bar_px[i]))
        cv2.circle(img, bp, lw + 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, bp, lw + 4, _speed_color(a.bar_v[i, 1], self.vmax), -1, cv2.LINE_AA)
        return img, labels

    # ------------------------------------------------------------ panel layer
    def draw_panel(self, d: ImageDraw.ImageDraw, i: int) -> None:
        a, t, f = self.a, self.t, self.f
        x0, W, H = self.vw, self.pw, self.H
        pad = 18
        x, w = x0 + pad, W - 2 * pad
        d.rectangle([x0, 0, x0 + W, H], fill=BG)
        y = 12
        d.text((x, y), "AI FORM COACH", font=f.label, fill=ACCENT)
        y += 22
        title = tr(a.ex.name, self.lang).upper()
        tf = f.lg if d.textlength(title, font=f.lg) <= w else f.mdb
        d.text((x, y + (0 if tf is f.lg else 6)), _fit(d, title, tf, w), font=tf, fill=FG)
        y += 42

        # rep counter + phase
        rep_idx, ph = phase_at(a.reps, i)
        done = sum(1 for r in a.reps if r.end <= i)
        cur = rep_idx if ph != "rest" else done
        d.text((x, y), t["rep"], font=f.sm, fill=MUTED)
        d.text((x, y + 18), f"{cur or 0}/{len(a.reps)}", font=f.xl, fill=FG)
        label = tr(a.ex.phases[ph], self.lang)
        tw = d.textlength(label, font=f.mdb)
        px0 = x0 + W - pad - tw - 24
        d.rounded_rectangle([px0, y + 22, x0 + W - pad, y + 54], radius=16, fill=PHASE_COLOR[ph])
        d.text((px0 + 12, y + 27), label, font=f.mdb, fill=(15, 15, 15))
        y += 74

        # live bar speed
        v = a.bar_v[i, 1] / 100.0
        d.text((x, y), t["speed"], font=f.sm, fill=MUTED)
        arrow = "▲" if v > 0.03 else ("▼" if v < -0.03 else "■")
        d.text((x, y + 18), f"{arrow} {abs(v):.2f} {t['ms']}", font=f.lg, fill=FG)
        y += 58

        # bar-height chart
        d.text((x, y), t["height"], font=f.xs, fill=MUTED)
        y += 18
        ch = 96
        self._chart(d, x, y, w, ch, i)
        y += ch + 14

        # velocity bars
        d.text((x, y), t["vel"], font=f.xs, fill=MUTED)
        y += 18
        y = self._velbars(d, x, y, w, i) + 10

        # checklist of the last completed rep
        finished = [k for k, r in enumerate(a.reps) if r.end <= i]
        if not finished:
            d.text((x, y), t["checks"] + " –", font=f.xs, fill=MUTED)
            y += 20
            for line in _wrap(d, t["wait"], f.sm, w, 2):
                d.text((x, y), line, font=f.sm, fill=MUTED)
                y += 20
            return
        k = finished[-1]
        m = a.rep_metrics[k]
        d.text((x, y), f"{t['checks']} {k + 1}", font=f.xs, fill=MUTED)
        g = m.get("grade", "-")
        gtxt = f"{t['grade']} {g}"
        d.text((x0 + W - pad - d.textlength(gtxt, font=f.mdb), y - 4), gtxt, font=f.mdb,
               fill=OK if g == "A" else WARN if g in ("B", "C") else FAIL)
        y += 20
        row = max(18, int((H - y - 8) / max(1, len(a.rep_checks[k]))))
        for c in a.rep_checks[k]:
            col = STATUS_COLOR[c.status]
            d.ellipse([x, y + 2, x + 16, y + 18], fill=col)
            d.text((x + 8, y + 10), STATUS_ICON[c.status], font=f.xs, fill=(15, 15, 15), anchor="mm")
            name = _fit(d, c.name, f.sm, int(w * 0.47))
            d.text((x + 24, y + 1), name, font=f.sm, fill=FG)
            det = _fit(d, c.detail, f.xs, int(w * 0.50) - 4)
            d.text((x0 + W - pad - d.textlength(det, font=f.xs), y + 3), det, font=f.xs, fill=MUTED)
            y += row

    def _chart(self, d, x, y, w, h, i):
        a = self.a
        s = a.signal
        n = len(s)
        lo, hi = float(np.min(s)), float(np.max(s))
        rng = max(hi - lo, 1e-6)
        d.rectangle([x, y, x + w, y + h], outline=(45, 49, 60))
        for r in a.reps:
            xa, xb = x + w * r.start / n, x + w * r.end / n
            d.rectangle([xa, y + 1, xb, y + h - 1], fill=(28, 34, 46))
        xs = x + w * np.arange(n) / max(n - 1, 1)
        ys = y + h - 4 - (h - 8) * (s - lo) / rng
        d.line(list(zip(xs[: i + 1], ys[: i + 1])), fill=ACCENT, width=2)
        if i + 1 < n:
            d.line(list(zip(xs[i:], ys[i:])), fill=(70, 75, 88), width=1)
        d.line([(xs[i], y), (xs[i], y + h)], fill=FG, width=1)
        d.ellipse([xs[i] - 4, ys[i] - 4, xs[i] + 4, ys[i] + 4], fill=ACCENT)
        d.text((x + 4, y + 2), f"{hi:.0f}", font=self.f.xs, fill=MUTED)
        d.text((x + 4, y + h - 16), f"{lo:.0f}", font=self.f.xs, fill=MUTED)

    def _velbars(self, d, x, y, w, i):
        a, f = self.a, self.f
        reps = [(k, r) for k, r in enumerate(a.reps) if r.end <= i]
        bh = 46
        if not a.reps:
            return y + bh
        best = max(m["mcv"] for m in a.rep_metrics) or 1
        slot = w / max(len(a.reps), 1)
        bw = min(46, slot * 0.6)
        for k, r in reps:
            m = a.rep_metrics[k]
            hh = bh * m["mcv"] / best
            cx = x + slot * (k + 0.5)
            col = OK if (m["pct_best"] or 0) >= 80 else WARN if (m["pct_best"] or 0) >= 65 else FAIL
            d.rectangle([cx - bw / 2, y + bh - hh, cx + bw / 2, y + bh], fill=col)
            d.text((cx, y + bh + 9), f"{m['mcv']:.2f}", font=f.xs, fill=FG, anchor="mm")
        y += bh + 18
        if len(reps) >= 2:
            mc = [a.rep_metrics[k]["mcv"] for k, _ in reps]
            loss = 100 * (max(mc) - mc[-1]) / max(max(mc), 1e-6)
            d.text((x, y), f"{self.t['loss']}: {loss:.0f}%", font=f.xs, fill=MUTED)
            y += 16
        return y

    # ------------------------------------------------------------ labels (PIL)
    def draw_labels(self, d: ImageDraw.ImageDraw, labels: list) -> None:
        for kind, pt, text in labels:
            x, y = float(pt[0]) + 10, float(pt[1]) - 26
            tw = d.textlength(text, font=self.f.mdb)
            d.rounded_rectangle([x - 4, y - 2, x + tw + 4, y + 22], radius=6, fill=(0, 0, 0))
            d.text((x, y), text, font=self.f.mdb, fill=(255, 255, 255))

    # ------------------------------------------------------------ summary card
    def summary_card(self) -> np.ndarray:
        a, t, f = self.a, self.t, self.f
        img = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(img)
        x, w = 40, self.W - 80
        y = 28
        d.text((x, y), "AI FORM COACH · " + t["summary"], font=f.label, fill=ACCENT)
        y += 26
        st = a.report["set"]
        d.text((x, y), f"{tr(a.ex.name, self.lang)} — {st['reps']} × · {t['grade']} {st['grade']}",
               font=f.lg, fill=FG)
        y += 44
        tracking = a.report["tracking"]
        sub = f"{t['tracked']} {tracking['frames_with_pose']}/{tracking['frames']} {t['frames']}"
        if st.get("velocity_loss_pct") is not None:
            sub += f" · {t['loss']} {st['velocity_loss_pct']:.0f}%"
        d.text((x, y), sub, font=f.md, fill=MUTED)
        y += 34
        # per-rep strip
        for m in a.rep_metrics:
            g = m.get("grade", "-")
            col = OK if g == "A" else WARN if g in ("B", "C") else FAIL
            d.rounded_rectangle([x, y, x + 150, y + 64], radius=10, fill=(28, 34, 46))
            d.text((x + 12, y + 8), f"{t['rep']} {m['rep']}", font=f.sm, fill=MUTED)
            d.text((x + 12, y + 28), g, font=f.lg, fill=col)
            d.text((x + 58, y + 32), f"{m['mcv']:.2f} {t['ms']}", font=f.sm, fill=FG)
            x += 162
            if x + 150 > self.W - 40:
                break
        x = 40
        y += 84
        y_cols = y
        col_w = int(self.W * 0.52)
        d.text((x, y), t["fixes"], font=f.label, fill=ACCENT)
        y += 26
        pr = [p for p in a.report["priorities"] if p["severity"] > 0][:4]
        if not pr:
            d.text((x, y), t["none"], font=f.md, fill=OK)
        for p in pr:
            col = FAIL if p["fail"] else WARN
            d.ellipse([x, y + 4, x + 14, y + 18], fill=col)
            head = _fit(d, f"{p['name']}  ({p['fail'] + p['warn']}/{p['reps']})", f.mdb, col_w - 24)
            d.text((x + 24, y), head, font=f.mdb, fill=FG)
            y += 26
            for line in _wrap(d, p["cue"] or "", f.md, col_w - 24, 3):
                d.text((x + 24, y), line, font=f.md, fill=MUTED)
                y += 23
            y += 8
            if y > self.H - 40:
                break
        self._matrix(d, 40 + col_w + 30, y_cols, self.W - (40 + col_w + 30) - 40)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _matrix(self, d, x, y, w):
        """Rows = checks, columns = reps, one coloured dot per result."""
        a, f = self.a, self.f
        if not a.rep_checks:
            return
        d.text((x, y), self.t["matrix"], font=f.label, fill=ACCENT)
        y += 28
        n_rep = len(a.rep_checks)
        cell = max(18, min(34, int((w * 0.45) / max(n_rep, 1))))
        name_w = w - cell * n_rep - 8
        for k in range(n_rep):
            d.text((x + name_w + cell * k + cell / 2, y), str(k + 1), font=f.xs, fill=MUTED, anchor="mt")
        y += 20
        for ci, chk in enumerate(a.rep_checks[0]):
            d.text((x, y + 2), _fit(d, chk.name, f.sm, name_w - 6), font=f.sm, fill=FG)
            for k in range(n_rep):
                st = a.rep_checks[k][ci].status
                cx = x + name_w + cell * k + cell / 2
                r = cell * 0.32
                d.ellipse([cx - r, y + 11 - r, cx + r, y + 11 + r], fill=STATUS_COLOR[st])
                d.text((cx, y + 11), STATUS_ICON[st], font=f.xs, fill=(15, 15, 15), anchor="mm")
            y += max(24, cell - 4)

    # ------------------------------------------------------------ main
    def frame(self, raw: np.ndarray, i: int) -> np.ndarray:
        vid, labels = self.draw_video(raw, i)
        canvas = Image.new("RGB", (self.W, self.H), BG)
        canvas.paste(Image.fromarray(cv2.cvtColor(vid, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(canvas)
        self.draw_labels(d, labels)
        self.draw_panel(d, i)
        return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


class _Writer:
    """Pipe raw frames into FFmpeg (H.264, yuv420p, faststart); fall back to OpenCV."""

    def __init__(self, path: str, w: int, h: int, fps: float):
        self.proc = self.cv = None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
                   "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.cv.release()


def render_video(a: Analysis, video_path: str, out_path: str, max_side: int | None = 960,
                 out_h: int = 720, summary_s: float = 4.0) -> str:
    """Render the annotated video. `max_side` must match the value used for tracking."""
    r = Renderer(a, out_h=out_h)
    W, H = r.W + (r.W % 2), r.H + (r.H % 2)
    wr = _Writer(out_path, W, H, a.body.fps)
    n = a.body.n
    for i, raw in enumerate(iter_frames(video_path, max_side)):
        if i >= n:
            break
        fr = r.frame(raw, i)
        if fr.shape[1] != W or fr.shape[0] != H:
            fr = cv2.copyMakeBorder(fr, 0, H - fr.shape[0], 0, W - fr.shape[1], cv2.BORDER_CONSTANT, value=BG[::-1])
        wr.write(fr)
    card = r.summary_card()
    card = cv2.copyMakeBorder(card, 0, H - card.shape[0], 0, W - card.shape[1], cv2.BORDER_CONSTANT, value=BG[::-1])
    for _ in range(int(summary_s * a.body.fps)):
        wr.write(card)
    wr.close()
    return out_path


def render_keyframes(a: Analysis, video_path: str, out_dir: str, max_side: int | None = 960) -> list[str]:
    """Save the annotated turnaround + lockout frame of every rep (used by the Claude coach)."""
    want = {}
    for rep in a.reps:
        want[rep.far] = f"rep{rep.index}_turnaround.jpg"
        top = rep.end if a.ex.lockout_at == "rest" else (rep.far_in + rep.far_out) // 2
        if a.ex.lockout_at == "far":
            want[rep.start] = f"rep{rep.index}_start.jpg"
        else:
            want[top] = f"rep{rep.index}_top.jpg"
    if not want:
        return []
    r = Renderer(a)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = []
    for i, raw in enumerate(iter_frames(video_path, max_side)):
        if i in want:
            vid, labels = r.draw_video(raw, i)
            img = Image.fromarray(cv2.cvtColor(vid, cv2.COLOR_BGR2RGB))
            r.draw_labels(ImageDraw.Draw(img), labels)
            p = str(Path(out_dir) / want[i])
            img.save(p, quality=88)
            paths.append(p)
        if i > max(want):
            break
    return sorted(paths)
