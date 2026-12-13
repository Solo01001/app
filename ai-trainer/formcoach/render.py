"""Step 5: draw the analysis onto the video and encode it (OpenCV + Pillow + FFmpeg).

Laid out like the original: the footage with the body line, numbered markers,
the mid-foot (or centre-of-the-feet) line, the dotted bar path and the back
outline from the body mask; and a live panel with the rep score /100, the
phase tabs, one box per rep, the bar-height + bar-speed chart, the speed now,
"Rep N numbers", the numbered live values, the rep checks (scored or
"waiting") and a cue banner. The video ends on a "Technique analysis" card.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyze import Analysis
from .body import midfoot
from .exercises.base import SCORED, STATUS_LABEL, tr
from .landmarks import CONNECTIONS, IDX
from .measures import feet_centre_x
from .pose import iter_frames
from .reps import phase_at

# ---------------------------------------------------------------- style
PANEL_W = 480
NAVY_TOP, NAVY_BOT = (19, 30, 58), (10, 16, 34)
CARD = (27, 39, 70)
FG = (240, 244, 252)
MUTED = (139, 153, 184)
CYAN = (62, 203, 255)
AMBER = (245, 178, 61)
LIME = (182, 232, 52)
ORANGE = (247, 160, 40)
PINK = (236, 72, 110)
STATUS_COLOR = {"ok": (52, 199, 140), "warn": (245, 178, 61), "fail": (236, 72, 110), "variant": (139, 110, 246),
                "note": (150, 158, 176), "na": (80, 90, 112), "pending": (64, 76, 104)}

FONT_FILES = {
    "regular": ["Inter-Regular.otf", "Inter-Regular.ttf", "DejaVuSans.ttf"],
    "medium": ["Inter-Medium.otf", "Inter-Medium.ttf", "DejaVuSans.ttf"],
    "semibold": ["Inter-SemiBold.otf", "Inter-SemiBold.ttf", "DejaVuSans-Bold.ttf"],
    "bold": ["Inter-Bold.otf", "Inter-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "display": ["InterDisplay-Bold.otf", "InterDisplay-Bold.ttf", "Inter-Bold.otf", "DejaVuSans-Bold.ttf"],
    "black": ["InterDisplay-ExtraBold.otf", "InterDisplay-Black.otf", "Inter-ExtraBold.otf", "DejaVuSans-Bold.ttf"],
}


def _font_dirs() -> list[Path]:
    dirs = [Path(os.environ["FORMCOACH_FONTS"])] if os.environ.get("FORMCOACH_FONTS") else []
    dirs += [Path(p) for p in ("/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/inter",
                               "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts",
                               "C:/Windows/Fonts")]
    dirs += [Path.home() / ".local/share/fonts", Path.home() / "Library/Fonts"]
    try:
        import matplotlib
        dirs.append(Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf")
    except Exception:
        pass
    return dirs


_FONT_CACHE: dict = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for name in FONT_FILES[kind]:
        for d in _font_dirs():
            p = d / name
            if p.exists():
                f = ImageFont.truetype(str(p), size)
                _FONT_CACHE[key] = f
                return f
    f = ImageFont.load_default(size)
    _FONT_CACHE[key] = f
    return f


T = {
    "en": {"view": {"side": "side view", "front": "front view"}, "rep": "rep", "of": "of", "numbers": "numbers",
           "live": "Live", "now": "now", "checks": "checks", "scored": "scored", "speed_now": "bar speed now",
           "rising": "bar rising", "lowering": "bar lowering", "still": "bar still", "ms": "m/s", "s": "s",
           "midfoot": "midfoot", "centre": "centre of the feet", "clean": "Clean rep, keep it up",
           "analysis": "Technique analysis", "reps_an": "reps analysed, every frame", "avg": "average score out of 100",
           "variant": "recognised variant", "fix": "to fix", "err": "error", "errs": "errors", "bord": "borderline",
           "spd": "average speed up", "drop": "peak drops {d:.0f}% by rep {n}", "next": "Next session: 3 things",
           "nothing": "Nothing to fix. Keep the load and add a rep next time.", "of_s": "of"},
    "uk": {"view": {"side": "вид збоку", "front": "вид спереду"}, "rep": "повт.", "of": "з", "numbers": "числа",
           "live": "Наживо", "now": "зараз", "checks": "перевірки", "scored": "оцінено", "speed_now": "швидкість зараз",
           "rising": "штанга йде вгору", "lowering": "штанга йде вниз", "still": "штанга нерухома", "ms": "м/с",
           "s": "с", "midfoot": "середина стопи", "centre": "центр стоп", "clean": "Чисте повторення, так тримати",
           "analysis": "Аналіз техніки", "reps_an": "повторень, кожен кадр", "avg": "середній бал зі 100",
           "variant": "розпізнаний варіант", "fix": "виправити", "err": "помилка", "errs": "помилки",
           "bord": "на межі", "spd": "сер. швидкість вгору", "drop": "пік падає на {d:.0f}% до {n}-го повт.",
           "next": "Наступне тренування: 3 речі", "nothing": "Виправляти нічого. Залиште вагу і додайте повторення.",
           "of_s": "з"},
}
UNIT = {"uk": {"m/s": "м/с", "s": "с", "cm": "см", "mm": "мм"}, "en": {}}


def _u(unit: str, lang: str) -> str:
    return UNIT.get(lang, {}).get(unit, unit)


def _fit(d: ImageDraw.ImageDraw, text: str, f, width: float) -> str:
    if d.textlength(text, font=f) <= width:
        return text
    while text and d.textlength(text + "…", font=f) > width:
        text = text[:-1]
    return text + "…"


def _wrap(d: ImageDraw.ImageDraw, text: str, f, width: float, max_lines: int = 3) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = _fit(d, lines[-1] + " …", f, width)
    return lines


def _gradient(w: int, h: int, top, bot) -> Image.Image:
    y = np.linspace(0, 1, h)[:, None, None]
    arr = (np.array(top) * (1 - y) + np.array(bot) * y).astype(np.uint8)
    return Image.fromarray(np.broadcast_to(arr, (h, w, 3)).copy())


AT_FRAME = {"pre": lambda r: r.pre, "start": lambda r: r.start, "far_in": lambda r: r.far_in,
            "far_out": lambda r: r.far_out, "end": lambda r: r.end}


class Renderer:
    def __init__(self, a: Analysis, out_h: int = 960):
        self.a = a
        self.lang = a.lang if a.lang in T else "en"
        self.t = T[self.lang]
        b = a.body
        self.H = out_h
        self.k = out_h / 960.0                         # panel scale
        self.scale = out_h / b.height
        self.vw, self.vh = int(round(b.width * self.scale)), out_h
        self.pw = int(round(PANEL_W * self.k))
        self.W = self.vw + self.pw
        self.px = b.to_px(b.P) * self.scale            # (N, 33, 2) smoothed landmark pixels
        self.bar_px = b.to_px(a.bar) * self.scale
        self.front = b.view == "front"
        self.bg = _gradient(self.pw, self.H, NAVY_TOP, NAVY_BOT)
        self.live = [lv for lv in a.ex.live if lv.id in a.live]
        self.markers = [lv for lv in self.live if lv.marker][:4]
        self.check_by_id = {c.id: c for c in a.ex.checks}
        # where to draw the vertical reference line
        if self.front:
            x = float(np.median(feet_centre_x(b)))
            self.ref_x, self.ref_label = b.to_px(np.array([[x, 0.0]]))[0, 0] * self.scale, self.t["centre"]
        else:
            mf, _ = midfoot(b)
            self.ref_x = float(np.median(b.to_px(mf)[:, 0])) * self.scale
            self.ref_label = self.t["midfoot"]
        self.floor_px = float(np.percentile(np.max(self.px[:, [IDX["left_heel"], IDX["right_heel"],
                                                                 IDX["left_foot_index"], IDX["right_foot_index"]], 1],
                                                     axis=1), 50))
        self.has_back = "lowback" in a.live
        if self.front:
            from .exercises.base import hand_point
            self.hand_px = [b.to_px(hand_point(b, s)) * self.scale for s in ("left", "right")]

    def f(self, kind: str, size: float):
        return font(kind, max(8, int(round(size * self.k))))

    # ------------------------------------------------------------ rep state helpers
    def rep_state(self, i: int):
        """(rep index 0-based or None, phase key, checks scored so far for that rep)."""
        a = self.a
        idx, ph = phase_at(a.reps, i)
        if idx is None:
            return None, ph
        return idx - 1, ph

    def scored(self, k: int, i: int) -> list[tuple]:
        """For rep k at frame i: [(CheckResult, available: bool)]."""
        r = self.a.reps[k]
        return [(c, i >= AT_FRAME[c.at](r)) for c in self.a.rep_checks[k]]

    def running_score(self, k: int, i: int) -> int | None:
        sc = [c.score for c, av in self.scored(k, i) if av and c.status in SCORED and c.score is not None]
        return round(float(np.mean(sc))) if sc else None

    # ------------------------------------------------------------ video layer
    def _marker_point(self, lv, i: int) -> np.ndarray:
        b, p = self.a.body, self.px[i]
        side = b.side
        m = lv.marker
        if m == "torso":
            return 0.5 * (p[IDX[f"{side}_shoulder"]] + p[IDX[f"{side}_hip"]])
        if m == "lowback":
            pt = self.back_pts[int(len(self.back_pts) * 0.3)] if self.back_pts is not None else None
            if pt is not None:
                return pt
            return p[IDX[f"{side}_hip"]] + 0.3 * (p[IDX[f"{side}_shoulder"]] - p[IDX[f"{side}_hip"]])
        if m == "bar_left":
            if self.front:
                lh, rh = self.hand_px[0][i], self.hand_px[1][i]
            else:
                lh, rh = p[IDX["left_wrist"]], p[IDX["right_wrist"]]
            return lh if lh[0] < rh[0] else rh
        if self.front and m in ("hip", "shoulder", "knee", "elbow", "wrist"):
            l, r = p[IDX[f"left_{m}"]], p[IDX[f"right_{m}"]]
            return r if r[0] > l[0] else l                      # the joint on the image-right side
        return p[IDX[f"{side}_{m}"]]

    def _back_outline(self, i: int) -> np.ndarray | None:
        """Back contour from the body mask (side view), hip -> upper back, in output pixels."""
        a = self.a
        masks = a.track.masks
        if masks is None or i >= len(masks):
            return None
        from .backline import _edge_distance
        b = a.body
        m = masks[i].astype(np.float32) / 255.0
        mh, mw = m.shape
        sx, sy = mw / a.track.width, mh / a.track.height
        sh = b.to_px(b.j("shoulder")[i:i + 1])[0] * np.array([sx, sy])
        hp = b.to_px(b.j("hip")[i:i + 1])[0] * np.array([sx, sy])
        ax = sh - hp
        L = float(np.linalg.norm(ax))
        if L < 8:
            return None
        u = ax / L
        n = np.array([-u[1], u[0]])
        if n[0] * (-b.facing) < 0:
            n = -n
        pts = []
        for t in np.linspace(-0.02, 0.85, 22):
            d = _edge_distance(m, hp + t * ax, n, 0.8 * L)
            if not np.isnan(d):
                q = hp + t * ax + d * n
                pts.append([q[0] / sx * self.scale, q[1] / sy * self.scale])
        return np.array(pts) if len(pts) > 4 else None

    def draw_video(self, frame: np.ndarray, i: int) -> np.ndarray:
        a, b = self.a, self.a.body
        img = cv2.resize(frame, (self.vw, self.vh), interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR)
        k = self.k
        # reference line (mid-foot / centre of the feet), dotted
        x = int(round(self.ref_x))
        for y in range(int(30 * k), int(self.floor_px), int(12 * k)):
            cv2.circle(img, (x, y), max(1, int(2 * k)), (235, 235, 235), -1, cv2.LINE_AA)
        if not b.detected[i]:
            return img
        p = self.px[i]
        lw = max(2, int(round(3 * k)))
        self.back_pts = None
        if self.front:
            body_ids = set(range(11, 17)) | set(range(23, 29))
            for s_, e_ in CONNECTIONS:
                if s_ in body_ids and e_ in body_ids:
                    cv2.line(img, tuple(np.int32(p[s_])), tuple(np.int32(p[e_])), LIME[::-1], lw, cv2.LINE_AA)
            # bar line through both hands, extended past them
            hl, hr = self.hand_px[0][i], self.hand_px[1][i]
            d = hr - hl
            cv2.line(img, tuple(np.int32(hl - 0.25 * d)), tuple(np.int32(hr + 0.25 * d)), ORANGE[::-1], lw + 1,
                     cv2.LINE_AA)
            joints = [IDX[f"{s}_{j}"] for s in ("left", "right") for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
        else:
            s = b.side
            chain_leg = [IDX[f"{s}_{j}"] for j in ("ankle", "knee", "hip", "shoulder")]
            chain_arm = [IDX[f"{s}_{j}"] for j in ("shoulder", "elbow", "wrist")]
            cv2.polylines(img, [np.int32(p[chain_leg])], False, LIME[::-1], lw + 1, cv2.LINE_AA)
            cv2.polylines(img, [np.int32(p[chain_arm])], False, ORANGE[::-1], lw + 1, cv2.LINE_AA)
            cv2.line(img, tuple(np.int32(p[IDX[f"{s}_heel"]])), tuple(np.int32(p[IDX[f"{s}_foot_index"]])),
                     LIME[::-1], lw, cv2.LINE_AA)
            joints = chain_leg + chain_arm[1:]
            if self.has_back:
                self.back_pts = self._back_outline(i)
                if self.back_pts is not None:
                    cv2.polylines(img, [np.int32(self.back_pts)], False, LIME[::-1], lw, cv2.LINE_AA)
        for j in joints:
            c = tuple(np.int32(p[j]))
            cv2.circle(img, c, lw + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, lw + 2, (40, 40, 40), 1, cv2.LINE_AA)
        # bar path (dotted) and the bar now
        step = max(1, int(round(a.body.fps / 12)))
        for q in self.bar_px[: i + 1: step]:
            cv2.circle(img, tuple(np.int32(q)), max(1, int(2 * k)), (245, 245, 245), -1, cv2.LINE_AA)
        bp = tuple(np.int32(self.bar_px[i]))
        cv2.circle(img, bp, int(10 * k), CYAN[::-1], max(2, int(3 * k)), cv2.LINE_AA)
        cv2.circle(img, bp, int(4 * k), (255, 255, 255), -1, cv2.LINE_AA)
        return img

    def draw_markers(self, d: ImageDraw.ImageDraw, i: int) -> None:
        if not self.a.body.detected[i]:
            return
        k = self.k
        r = 13 * k
        f = self.f("bold", 15)
        for n, lv in enumerate(self.markers, 1):
            pt = self._marker_point(lv, i)
            if self.front:
                cx, cy = float(pt[0]), float(pt[1])
            else:
                cx, cy = float(pt[0]) + self.a.body.facing * 52 * k, float(pt[1])
                d.line([(float(pt[0]), cy), (cx, cy)], fill=AMBER, width=max(1, int(2 * k)))
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=AMBER, outline=(30, 30, 30), width=max(1, int(k)))
            d.text((cx, cy), str(n), font=f, fill=(25, 25, 25), anchor="mm")
        # label of the reference line
        lf = self.f("medium", 14)
        d.text((self.ref_x + 6 * k, self.floor_px - 4 * k), self.ref_label, font=lf, fill=(240, 240, 240), anchor="ls")

    # ------------------------------------------------------------ panel
    def draw_panel(self, canvas: Image.Image, i: int) -> None:
        a, t, k, lang = self.a, self.t, self.k, self.lang
        x0 = self.vw
        canvas.paste(self.bg, (x0, 0))
        d = ImageDraw.Draw(canvas)
        pad = 22 * k
        X, Wd = x0 + pad, self.pw - 2 * pad
        R = x0 + self.pw - pad
        k_rep, ph = self.rep_state(i)
        done = [kk for kk, r in enumerate(a.reps) if r.end <= i]
        cur = k_rep if k_rep is not None else (done[-1] if done else None)

        # header: name, score
        y = 16 * k
        name = a.name.upper()
        nf = self.f("black", 34)
        score = self.running_score(cur, i) if cur is not None else None
        sf, sf2 = self.f("black", 44), self.f("bold", 16)
        stxt = f"{score}" if score is not None else "–"
        sw = d.textlength(stxt, font=sf) + d.textlength("/100", font=sf2) + 4 * k
        for size in (34, 30, 26, 22):
            nf = self.f("black", size)
            if d.textlength(name, font=nf) <= Wd - sw - 10 * k:
                break
        d.text((X, y + (34 - size) * 0.6 * k), _fit(d, name, nf, Wd - sw - 10 * k), font=nf, fill=FG)
        d.text((R - d.textlength("/100", font=sf2), y + 30 * k), "/100", font=sf2, fill=CYAN)
        d.text((R - sw, y - 6 * k), stxt, font=sf, fill=FG)
        y += 44 * k
        rep_txt = f"{t['rep']} {cur + 1} {t['of']} {len(a.reps)}" if cur is not None else f"{len(a.reps)} {t['rep']}"
        d.text((X, y), f"{t['view'][a.body.view]}, {rep_txt}", font=self.f("regular", 15), fill=MUTED)
        y += 26 * k

        # phase tabs
        tabs = a.ex.tabs
        gap = 6 * k
        tw = (Wd - gap * (len(tabs) - 1)) / len(tabs)
        th = 28 * k
        for n, (keys, label) in enumerate(tabs):
            tx = X + n * (tw + gap)
            active = ph in keys and (ph != "rest" or k_rep is None)
            d.rounded_rectangle([tx, y, tx + tw, y + th], radius=5 * k, fill=CYAN if active else CARD)
            d.text((tx + tw / 2, y + th / 2), tr(label, lang), font=self.f("semibold", 14),
                   fill=(10, 20, 40) if active else MUTED, anchor="mm")
        y += th + 8 * k

        # rep boxes with mini status bars
        nrep = max(1, len(a.reps))
        show = list(range(len(a.reps)))[-6:]
        bw = (Wd - gap * (max(len(show), 3) - 1)) / max(len(show), 3)
        bh = 46 * k
        for n, kk in enumerate(show):
            bx = X + n * (bw + gap)
            is_cur = kk == cur
            d.rounded_rectangle([bx, y, bx + bw, y + bh], radius=5 * k, fill=CARD,
                                outline=CYAN if is_cur else None, width=max(1, int(2 * k)))
            d.text((bx + 8 * k, y + 6 * k), f"{t['rep']}{kk + 1}" if lang == "en" else f"{kk + 1}", font=self.f("medium", 12),
                   fill=MUTED)
            started = i >= a.reps[kk].pre
            sc = self.running_score(kk, i) if started else None
            d.text((bx + bw - 8 * k, y + 2 * k), f"{sc}" if sc is not None else "–", font=self.f("black", 24),
                   fill=FG, anchor="ra")
            items = self.scored(kk, i)
            seg = (bw - 16 * k) / max(len(items), 1)
            for m, (c, av) in enumerate(items):
                col = STATUS_COLOR[c.status] if (av and started) else STATUS_COLOR["pending"]
                sx = bx + 8 * k + m * seg
                d.rectangle([sx, y + bh - 11 * k, sx + seg - 2 * k, y + bh - 6 * k], fill=col)
        y += bh + 10 * k

        # chart: bar height + bar speed
        cf = self.f("semibold", 14)
        d.text((X, y), tr(a.ex.chart, lang), font=cf, fill=FG)
        dur = a.body.n / a.body.fps
        tt = f"{i / a.body.fps:.1f} {t['of_s']} {dur:.0f} {_u('s', lang)}"
        d.text((R, y + 2 * k), tt, font=self.f("regular", 12), fill=MUTED, anchor="ra")
        d.line([(X, y + 22 * k), (X + 34 * k, y + 22 * k)], fill=CYAN, width=max(1, int(2 * k)))
        y += 28 * k
        self._chart(d, X, y, Wd, 76 * k, 28 * k, i)
        y += (76 + 28 + 10) * k

        # speed now
        v = a.bar_v[i, 1] / 100.0
        big = self.f("black", 54)
        vt = f"{abs(v):.2f}"
        d.text((X, y - 6 * k), vt, font=big, fill=FG)
        vx = X + d.textlength(vt, font=big) + 8 * k
        d.text((vx, y + 36 * k), _u("m/s", lang), font=self.f("semibold", 15), fill=MUTED)
        state = "rising" if v > 0.05 else ("lowering" if v < -0.05 else "still")
        arrow = {"rising": "▲", "lowering": "▼", "still": ""}[state]
        if arrow:
            d.text((vx + 2 * k, y + 4 * k), arrow, font=self.f("bold", 22), fill=CYAN)
        d.text((X + Wd * 0.62, y + 10 * k), t["speed_now"], font=self.f("regular", 13), fill=MUTED)
        d.text((X + Wd * 0.62, y + 28 * k), t[state], font=self.f("semibold", 14), fill=CYAN)
        y += 66 * k

        # rep numbers
        k_num = cur
        d.text((X, y), f"{t['rep'].capitalize()} {k_num + 1 if k_num is not None else '–'} {t['numbers']}",
               font=self.f("bold", 15), fill=FG)
        y += 22 * k
        nums = a.ex.numbers
        colw = Wd / 2
        for n, num in enumerate(nums[:6]):
            cx = X + (n % 2) * colw
            cy = y + (n // 2) * 38 * k
            d.text((cx, cy), tr(num.name, lang), font=self.f("regular", 12), fill=MUTED)
            val = "…"
            if k_num is not None and i >= AT_FRAME[num.at](a.reps[k_num]):
                vv = a.rep_metrics[k_num].get(num.key)
                if vv is not None:
                    unit = _u(num.unit, lang)
                    val = num.fmt.format(v=vv) + ("°" if num.unit == "°" else f" {unit}")
            d.text((cx, cy + 14 * k), val, font=self.f("bold", 19), fill=FG)
        y += ((min(len(nums), 6) + 1) // 2) * 38 * k + 4 * k

        # live values
        d.text((X, y), t["live"], font=self.f("bold", 15), fill=FG)
        d.text((R, y + 2 * k), t["now"], font=self.f("regular", 12), fill=MUTED, anchor="ra")
        y += 22 * k
        rh = 19 * k
        marker_ids = [lv.id for lv in self.markers]
        n_checks = len(a.rep_checks[0]) if a.rep_checks else 0
        live_rows = list(self.live[:7])
        banner_top = self.H - 50 * k
        while len(live_rows) > len(self.markers) and \
                (banner_top - (y + len(live_rows) * rh + 30 * k)) / max(n_checks, 1) < 17 * k:
            live_rows.pop()
        for lv in live_rows:
            val = a.live[lv.id][i]
            if lv.id in marker_ids:
                nidx = marker_ids.index(lv.id) + 1
                cr = 8 * k
                d.ellipse([X, y + 2 * k, X + 2 * cr, y + 2 * k + 2 * cr], fill=AMBER)
                d.text((X + cr, y + 2 * k + cr), str(nidx), font=self.f("bold", 11), fill=(25, 25, 25), anchor="mm")
            else:
                d.ellipse([X + 5 * k, y + 7 * k, X + 11 * k, y + 13 * k], fill=CYAN)
            d.text((X + 24 * k, y + 1 * k), _fit(d, tr(lv.name, lang), self.f("medium", 14), Wd * 0.68), font=self.f("medium", 14),
                   fill=FG)
            if np.isfinite(val):
                u = _u(lv.unit, lang)
                vs = lv.fmt.format(v=val) + ("°" if lv.unit == "°" else ("x" if lv.unit == "x" else f" {u}"))
            else:
                vs = "–"
            d.text((R, y - 1 * k), vs, font=self.f("bold", 17), fill=AMBER, anchor="ra")
            y += rh
        y += 8 * k

        # rep checks
        d.text((X, y), f"{t['rep'].capitalize()} {cur + 1 if cur is not None else '–'} {t['checks']}",
               font=self.f("bold", 15), fill=FG)
        d.text((R, y + 2 * k), t["scored"], font=self.f("regular", 12), fill=MUTED, anchor="ra")
        y += 20 * k
        banner_h = 36 * k
        avail_h = self.H - y - banner_h - 14 * k
        items = self.scored(cur, i) if cur is not None else [(c, False) for c in (a.rep_checks[0] if a.rep_checks else [])]
        rowh = min(20 * k, avail_h / max(len(items), 1))
        cfnt = self.f("regular", min(13.5, rowh / k - 3.5))
        for c, av in items:
            col = STATUS_COLOR[c.status] if av else STATUS_COLOR["pending"]
            d.rectangle([X, y + rowh * 0.25, X + rowh * 0.5, y + rowh * 0.75], fill=col)
            d.text((X + rowh * 0.8, y + rowh / 2), _fit(d, c.name, cfnt, Wd * 0.66), font=cfnt,
                   fill=FG if av else MUTED, anchor="lm")
            val = c.short if av else tr(STATUS_LABEL["pending"], lang)
            d.text((R, y + rowh / 2), val, font=self.f("semibold" if av else "regular", min(13.5, rowh / k - 3.5)),
                   fill=FG if av else MUTED, anchor="rm")
            y += rowh

        # cue banner
        tip, good = self._banner(cur, i)
        if tip:
            by = self.H - banner_h - 10 * k
            d.rounded_rectangle([X, by, R, by + banner_h], radius=4 * k, fill=(52, 199, 140) if good else (245, 197, 66))
            d.text(((X + R) / 2, by + banner_h / 2), _fit(d, tip, self.f("bold", 15), Wd - 16 * k),
                   font=self.f("bold", 15), fill=(20, 24, 32), anchor="mm")

    def _banner(self, cur, i):
        if cur is None:
            return None, False
        avail = [(c, av) for c, av in self.scored(cur, i) if av]
        bad = [c for c, _ in avail if c.status in ("fail", "warn")]
        if bad:
            worst = sorted(bad, key=lambda c: (0 if c.status == "fail" else 1))[0]
            return worst.tip or worst.cue or worst.name, False
        if avail and self.a.reps[cur].end <= i:
            return self.t["clean"], True
        return None, False

    def _chart(self, d, x, y, w, h1, h2, i):
        a, k = self.a, self.k
        s, v = a.signal, a.bar_v[:, 1] / 100.0
        n = len(s)
        lo, hi = float(np.min(s)), float(np.max(s))
        rng = max(hi - lo, 1e-6)
        xs = x + w * np.arange(n) / max(n - 1, 1)
        ys = y + h1 - 6 * k - (h1 - 12 * k) * (s - lo) / rng
        for r in a.reps:
            d.rectangle([x + w * r.start / n, y, x + w * r.end / n, y + h1], fill=(24, 36, 64))
        d.line([(x, y + h1), (x + w, y + h1)], fill=(52, 66, 98), width=1)
        d.line(list(zip(xs[i:], ys[i:])), fill=(70, 84, 116), width=max(1, int(1.5 * k)))
        d.line(list(zip(xs[: i + 1], ys[: i + 1])), fill=CYAN, width=max(2, int(2.5 * k)))
        for r in a.reps:
            d.text((xs[r.far], y + 2 * k), str(r.index), font=self.f("semibold", 11), fill=MUTED, anchor="ma")
        d.text((x + 2 * k, y + 2 * k), f"{hi:+.0f}", font=self.f("regular", 10), fill=MUTED)
        d.text((x + 2 * k, y + h1 - 14 * k), f"{lo:+.0f}", font=self.f("regular", 10), fill=MUTED)
        # speed strip
        y2 = y + h1 + 4 * k
        vmax = max(float(np.percentile(np.abs(v), 99)), 0.1)
        mid = y2 + h2 / 2
        d.line([(x, mid), (x + w, mid)], fill=(52, 66, 98), width=1)
        vy = mid - (h2 / 2 - 2 * k) * np.clip(v / vmax, -1, 1)
        d.line(list(zip(xs[: i + 1], vy[: i + 1])), fill=(120, 140, 180), width=max(1, int(1.5 * k)))
        d.text((x + 2 * k, y2), _u("m/s", self.lang), font=self.f("regular", 10), fill=MUTED)
        # playhead
        d.line([(xs[i], y), (xs[i], y2 + h2)], fill=FG, width=1)
        d.ellipse([xs[i] - 5 * k, ys[i] - 5 * k, xs[i] + 5 * k, ys[i] + 5 * k], fill=CYAN, outline=FG)
        d.polygon([(xs[i], vy[i] - 7 * k), (xs[i] - 6 * k, vy[i] + 5 * k), (xs[i] + 6 * k, vy[i] + 5 * k)], fill=PINK)

    # ------------------------------------------------------------ summary card
    def summary_card(self) -> np.ndarray:
        a, t, lang = self.a, self.t, self.lang
        W, H = self.W, self.H
        k = H / 960.0
        img = Image.new("RGB", (W, H), (247, 245, 240))
        d = ImageDraw.Draw(img)
        # header band with grid paper
        hb = int(300 * k)
        d.rectangle([0, 0, W, hb], fill=(236, 236, 228))
        for gx in range(0, W, int(22 * k)):
            d.line([(gx, 0), (gx, hb)], fill=(222, 224, 214))
        for gy in range(0, hb, int(22 * k)):
            d.line([(0, gy), (W, gy)], fill=(222, 224, 214))
        d.line([(0, hb), (W, hb)], fill=(40, 44, 60), width=max(2, int(3 * k)))
        X = int(50 * k)
        ink = (30, 34, 52)
        d.text((X, int(34 * k)), f"{t['analysis']}:", font=font("black", int(48 * k)), fill=ink)
        d.text((X, int(92 * k)), a.name.lower() if lang == "en" else a.name, font=font("black", int(48 * k)), fill=ink)
        st = a.report["set"]
        from .report import TXT as RTXT, VIEW as RVIEW, verdict
        rl = "uk" if lang == "uk" else "en"
        sub = RTXT[rl]["sideview"].format(view=RVIEW[rl][a.body.view], n=st["reps"])
        d.text((X, int(168 * k)), sub, font=font("semibold", int(20 * k)), fill=ink)
        desc = a.report.get("description") or ""
        yy = int(200 * k)
        for line in _wrap(d, desc, font("regular", int(17 * k)), W * 0.45, 3):
            d.text((X, yy), line, font=font("regular", int(17 * k)), fill=(90, 96, 112))
            yy += int(24 * k)
        # rep gauges
        gx0 = W * 0.52
        reps = a.rep_metrics[:6]
        gw = (W - gx0 - 40 * k) / max(len(reps), 1)
        rr = min(60 * k, gw * 0.36)
        for n, (m, checks) in enumerate(zip(reps, a.rep_checks)):
            cx, cy = gx0 + gw * (n + 0.5), hb * 0.52
            for q, c in enumerate(checks):
                ang = -np.pi / 2 + 2 * np.pi * q / max(len(checks), 1)
                p1 = (cx + np.cos(ang) * (rr + 10 * k), cy + np.sin(ang) * (rr + 10 * k))
                p2 = (cx + np.cos(ang) * (rr + 26 * k), cy + np.sin(ang) * (rr + 26 * k))
                d.line([p1, p2], fill=STATUS_COLOR[c.status], width=max(3, int(6 * k)))
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(250, 250, 246), outline=ink, width=max(2, int(4 * k)))
            d.text((cx, cy - 6 * k), str(m.get("score", "–")), font=font("black", int(40 * k)), fill=ink, anchor="mm")
            d.text((cx, cy + 26 * k), f"{t['rep']} {m['rep']}", font=font("medium", int(14 * k)), fill=ink, anchor="mm")
        # stats row
        y = hb + int(34 * k)
        cols = []
        cols.append((str(st["reps"]), t["reps_an"], ink))
        cols.append((str(st["score"] if st["score"] is not None else "–"),
                     f"{t['avg']} ({', '.join(str(s) for s in st['rep_scores'])})", ink))
        if a.variant:
            cols.append((tr(a.variant["name"], lang), t["variant"], (110, 80, 230)))
        ne, nb = len(st["errors"]), len(st["borderline"])
        cols.append((f"{ne} + {nb}", f"{t['fix']}: {ne} {t['err'] if ne == 1 else t['errs']}, {nb} {t['bord']}", PINK))
        if st["avg_speed_up"] is not None:
            sp = f"{st['avg_speed_up']:.2f} {_u('m/s', lang)}"
            lab = t["spd"] + (("; " + t["drop"].format(d=st["peak_drop_pct"], n=st["reps"])) if st.get("peak_drop_pct") else "")
            cols.append((sp, lab, ink))
        cw = (W - 2 * X) / len(cols)
        for n, (big, small, col) in enumerate(cols):
            cx = X + n * cw
            if n:
                d.line([(cx - 12 * k, y), (cx - 12 * k, y + 86 * k)], fill=(200, 200, 196), width=1)
            for size in (40, 34, 28, 24):
                bf = font("black", int(size * k))
                if d.textlength(big, font=bf) <= cw - 20 * k:
                    break
            d.text((cx, y + (40 - size) * 0.5 * k), _fit(d, big, bf, cw - 20 * k), font=bf, fill=col)
            yy = y + int(52 * k)
            for line in _wrap(d, small, font("regular", int(14 * k)), cw - 24 * k, 2):
                d.text((cx, yy), line, font=font("regular", int(14 * k)), fill=(90, 96, 112))
                yy += int(18 * k)
        y += int(112 * k)
        d.line([(X, y), (W - X, y)], fill=(210, 208, 200), width=1)
        y += int(18 * k)
        vf, vb = font("regular", int(18 * k)), font("bold", int(18 * k))
        label = ("Висновок: " if lang == "uk" else "Verdict: ")
        lines = _wrap(d, label + verdict(a), vf, W - 2 * X, 4)
        for n, line in enumerate(lines):
            if n == 0 and line.startswith(label):
                d.text((X, y), label, font=vb, fill=ink)
                d.text((X + d.textlength(label, font=vb), y), line[len(label):], font=vf, fill=ink)
            else:
                d.text((X, y), line, font=vf, fill=ink)
            y += int(27 * k)
        y += int(16 * k)
        d.line([(X, y), (W - X, y)], fill=(234, 120, 70), width=max(2, int(3 * k)))
        y += int(22 * k)
        d.text((X, y), t["next"], font=font("bold", int(22 * k)), fill=ink)
        y += int(40 * k)
        pr = [p for p in a.report["priorities"] if p["severity"] > 0][:3]
        if not pr:
            d.text((X, y), t["nothing"], font=font("medium", int(18 * k)), fill=ink)
        for n, p in enumerate(pr, 1):
            d.text((X, y - 4 * k), str(n), font=font("black", int(34 * k)), fill=(234, 120, 70))
            head = (p.get("tip") or p["name"]) + "."
            hf = font("bold", int(18 * k))
            d.text((X + 44 * k, y), head, font=hf, fill=ink)
            rest = p["cue"] or ""
            lines = _wrap(d, rest, font("regular", int(17 * k)), W - 2 * X - 60 * k - d.textlength(head, font=hf), 1)
            if lines:
                d.text((X + 54 * k + d.textlength(head, font=hf), y + 1 * k), lines[0], font=font("regular", int(17 * k)),
                       fill=(70, 76, 92))
            y += int(52 * k)
            if y > H - 40 * k:
                break
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------ main
    def frame(self, raw: np.ndarray, i: int) -> np.ndarray:
        self.back_pts = None
        vid = self.draw_video(raw, i)
        canvas = Image.new("RGB", (self.W, self.H), NAVY_BOT)
        canvas.paste(Image.fromarray(cv2.cvtColor(vid, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(canvas)
        self.draw_markers(d, i)
        self.draw_panel(canvas, i)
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


def _pad(fr: np.ndarray, W: int, H: int) -> np.ndarray:
    if fr.shape[1] == W and fr.shape[0] == H:
        return fr
    return cv2.copyMakeBorder(fr, 0, H - fr.shape[0], 0, W - fr.shape[1], cv2.BORDER_CONSTANT, value=NAVY_BOT[::-1])


def render_video(a: Analysis, video, out_path: str, max_side: int | None = 960, out_h: int = 960,
                 summary_s: float = 4.0) -> str:
    """Render the annotated video. `video` is a path (frames read with the same `max_side` used for
    tracking) or an iterable of BGR frames."""
    r = Renderer(a, out_h=out_h)
    W, H = r.W + (r.W % 2), r.H + (r.H % 2)
    wr = _Writer(out_path, W, H, a.body.fps)
    frames = iter_frames(video, max_side) if isinstance(video, (str, Path)) else video
    for i, raw in enumerate(frames):
        if i >= a.body.n:
            break
        wr.write(_pad(r.frame(raw, i), W, H))
    card = _pad(r.summary_card(), W, H)
    for _ in range(int(summary_s * a.body.fps)):
        wr.write(card)
    wr.close()
    return out_path


def render_keyframes(a: Analysis, video, out_dir: str, max_side: int | None = 960) -> list[str]:
    """Save the annotated frame at the turnaround and the start of every rep (used by the Claude coach)."""
    want = {}
    for rep in a.reps:
        want[rep.far] = f"rep{rep.index}_turnaround.jpg"
        want[rep.pre if rep.pre < rep.start else rep.start] = f"rep{rep.index}_start.jpg"
    if not want:
        return []
    r = Renderer(a, out_h=720)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = []
    frames = iter_frames(video, max_side) if isinstance(video, (str, Path)) else video
    for i, raw in enumerate(frames):
        if i in want:
            r.back_pts = None
            vid = r.draw_video(raw, i)
            img = Image.fromarray(cv2.cvtColor(vid, cv2.COLOR_BGR2RGB))
            r.draw_markers(ImageDraw.Draw(img), i)
            p = str(Path(out_dir) / want[i])
            img.save(p, quality=88)
            paths.append(p)
        if i > max(want):
            break
    return sorted(paths)


def render_card(a: Analysis, out_path: str, out_h: int = 960) -> str:
    cv2.imwrite(out_path, Renderer(a, out_h=out_h).summary_card())
    return out_path
