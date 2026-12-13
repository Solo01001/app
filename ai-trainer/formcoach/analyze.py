"""Step 4: per-rep metrics, checks and scores -> one JSON-able set report."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backline import lumbar_curve_mm
from .body import Body, build_body
from .exercises import get_exercise
from .exercises.base import SCORED, STATUS_LABEL, CheckResult, Exercise, RepCtx, SetCtx, run_checks, tr
from .pose import PoseTrack
from .reps import Rep, segment_reps
from .signal import odd_window, savgol

STATUS_ORDER = ["na", "ok", "note", "variant", "warn", "fail"]


@dataclass
class Analysis:
    ex: Exercise
    track: PoseTrack
    body: Body
    s: SetCtx
    rep_checks: list[list[CheckResult]]
    live: dict[str, np.ndarray]
    report: dict
    lang: str
    variant: dict | None = None
    rows: list[dict] = field(default_factory=list)

    # convenience
    @property
    def bar(self) -> np.ndarray:
        return self.s.bar

    @property
    def bar_v(self) -> np.ndarray:
        return self.s.bar_v

    @property
    def signal(self) -> np.ndarray:
        return self.s.signal

    @property
    def reps(self) -> list[Rep]:
        return self.s.reps

    @property
    def rep_metrics(self) -> list[dict]:
        return self.s.metrics

    @property
    def name(self) -> str:
        return tr(self.variant["name"], self.lang) if self.variant else tr(self.ex.name, self.lang)


def _rep_metrics(body: Body, ex: Exercise, rep: Rep, bar: np.ndarray, bar_v: np.ndarray,
                 sig: np.ndarray) -> dict:
    fps = body.fps
    away = (rep.far_in - rep.start) / fps
    hold = (rep.far_out - rep.far_in) / fps
    back = (rep.end - rep.far_out) / fps
    if ex.concentric == "away":
        t_con, t_ecc = away, back
        c0, c1 = rep.start, rep.far_in
    else:
        t_con, t_ecc = back, away
        c0, c1 = rep.far_out, rep.end
    dy = abs(float(bar[c1, 1] - bar[c0, 1]))
    mcv = dy / max(t_con, 1e-3) / 100.0                     # m/s, displacement / time
    pv = float(np.max(np.abs(bar_v[c0:c1 + 1, 1]))) / 100.0 if c1 > c0 else 0.0
    rom = abs(float(max(sig[rep.start], sig[rep.end]) - sig[rep.far]))
    x = bar[rep.start:rep.end + 1, 0]
    return {
        "rep": rep.index,
        "t_start": round(rep.start / fps, 2), "t_end": round(rep.end / fps, 2),
        "t_ecc": round(t_ecc, 2), "t_con": round(t_con, 2), "t_hold": round(hold, 2), "t_pause": round(hold, 2),
        "rom_cm": round(rom, 1), "bar_travel_cm": round(dy, 1),
        "mcv": round(mcv, 3), "peak_v": round(pv, 3),
        "bar_x_range_cm": round(float(x.max() - x.min()), 1),
    }


def analyze(track: PoseTrack, exercise: str, height_cm: float | None = None, lang: str = "uk",
            view: str | None = None) -> Analysis:
    ex = get_exercise(exercise)
    if not track.detected.any():
        raise ValueError("No person was detected in any frame. Film the whole body, closer and with better light.")
    body = build_body(track, height_cm=height_cm, view=view or None)
    win = odd_window(body.fps, 0.2)
    bar = savgol(ex.bar_point(body), win, 2)
    bar_v = savgol(bar, win, 2, deriv=1, dt=1.0 / body.fps)
    sig = ex.rep_signal(body, bar)
    reps = segment_reps(sig, body.fps, rest=ex.rest, min_rom=ex.min_rom_cm)
    metrics = [_rep_metrics(body, ex, r, bar, bar_v, sig) for r in reps]
    best = max((m["mcv"] for m in metrics), default=0.0)
    for m in metrics:
        m["pct_best"] = round(100.0 * m["mcv"] / best, 1) if best > 0 else None

    s = SetCtx(body=body, ex=ex, reps=reps, bar=bar, bar_v=bar_v, signal=sig, metrics=metrics)
    lb = lumbar_curve_mm(track, body)
    if lb is not None:
        s.extra["lowback_mm"] = lb
    if ex.prepare:
        ex.prepare(s)
    variant = ex.variant(s) if ex.variant else None

    checks = []
    for r, m in zip(reps, metrics):
        res = run_checks(RepCtx(s=s, rep=r, metrics=m), lang)
        scored = [c.score for c in res if c.status in SCORED and c.score is not None]
        m["score"] = round(float(np.mean(scored))) if scored else None
        checks.append(res)

    live = {}
    for lv in ex.live:
        if body.view in lv.views:
            try:
                live[lv.id] = np.asarray(lv.fn(s), float)
            except Exception:
                continue

    a = Analysis(ex=ex, track=track, body=body, s=s, rep_checks=checks, live=live, report={}, lang=lang,
                 variant=variant)
    a.rows = summary_rows(a)
    a.report = build_report(a)
    return a


# ---------------------------------------------------------------- summaries

def _worst(statuses: list[str]) -> str:
    return max(statuses, key=STATUS_ORDER.index) if statuses else "na"


def _join_reps(idx: list[int], lang: str) -> str:
    if lang == "uk":
        word = "повт."
        conj = "і"
    else:
        word = "rep" if len(idx) == 1 else "reps"
        conj = "and"
    if len(idx) == 1:
        return f"{word} {idx[0]}"
    return f"{word} {', '.join(str(i) for i in idx[:-1])} {conj} {idx[-1]}"


def summary_rows(a: Analysis) -> list[dict]:
    """One row per check: value per rep, overall status and a one-line conclusion."""
    lang = a.lang
    rows = []
    if not a.rep_checks:
        return rows
    ids = [c.id for c in a.rep_checks[0]]
    for ci, cid in enumerate(ids):
        res = [rc[ci] for rc in a.rep_checks]
        statuses = [c.status for c in res]
        chk = next(c for c in a.ex.checks if c.id == cid)
        norm = tr(chk.norm, lang) if chk.norm else res[0].target
        overall = _worst(statuses)
        off = [k + 1 for k, st in enumerate(statuses) if st in ("warn", "fail")]
        held = [k + 1 for k, st in enumerate(statuses) if st == "ok"]
        label = tr(STATUS_LABEL[overall], lang)
        if overall in ("ok", "na"):
            concl = f"{label}, {norm}"
        elif overall == "variant":
            concl = f"{label}, {res[0].cue or norm}"
        elif overall == "note":
            if cid == "speed" and len(a.rep_metrics) < 2:
                concl = (f"{label}, одне повторення, порівнювати нема з чим" if lang == "uk"
                         else f"{label}, one rep, nothing to compare")
            elif cid == "speed":
                peaks = [m["peak_v"] for m in a.rep_metrics]
                drop = 100 * (max(peaks) - peaks[-1]) / max(max(peaks), 1e-9)
                concl = (f"{label}, падає на {drop:.0f}% до {len(peaks)}-го повт." if lang == "uk"
                         else f"{label}, drops {drop:.0f}% by rep {len(peaks)}")
                if drop >= 15:
                    concl += ", рання втома" if lang == "uk" else ", early fatigue"
            else:
                concl = f"{label}, {res[-1].detail}"
        else:
            if len(off) == len(res):
                what = "кожне повторення" if lang == "uk" else "every rep"
            else:
                bad = "; ".join(res[k - 1].short for k in off)
                what = f"{_join_reps(off, lang)} ({bad})"
                if held:
                    what += f", {_join_reps(held, lang)} {'в нормі' if lang == 'uk' else 'held'}"
            aim = "ціль" if lang == "uk" else "aim for"
            concl = f"{label}, {what}; {aim} {res[0].target}"
        values = [float(c.value) for c in res if c.value is not None and c.status != "na"]
        rows.append({
            "id": cid, "name": res[0].name, "statuses": statuses, "shorts": [c.short for c in res],
            "overall": overall, "conclusion": concl, "norm": norm, "target": res[0].target,
            "cue": next((c.cue for c in res if c.cue), None),
            "tip": next((c.tip for c in res if c.tip), None),
            "range": [round(min(values), 2), round(max(values), 2)] if values else None, "unit": res[0].unit,
            "fail": statuses.count("fail"), "warn": statuses.count("warn"),
        })
    return rows


def build_report(a: Analysis) -> dict:
    ex, track, body, lang = a.ex, a.track, a.body, a.lang
    reps, metrics = a.reps, a.rep_metrics
    det, n = track.coverage()
    mcvs = [m["mcv"] for m in metrics]
    peaks = [m["peak_v"] for m in metrics]
    vloss = round(100.0 * (max(mcvs) - mcvs[-1]) / max(mcvs), 1) if len(mcvs) >= 2 and max(mcvs) > 0 else None
    pdrop = round(100.0 * (max(peaks) - peaks[-1]) / max(peaks), 1) if len(peaks) >= 2 and max(peaks) > 0 else None
    scores = [m["score"] for m in metrics if m.get("score") is not None]
    set_score = round(float(np.mean(scores))) if scores else None

    order = {c.id: k for k, c in enumerate(ex.checks)}      # checks are listed by importance
    priorities = []
    for r in a.rows:
        sev = 2 * r["fail"] + r["warn"]
        if sev > 0 or r["overall"] == "variant":
            priorities.append({"id": r["id"], "name": r["name"], "fail": r["fail"], "warn": r["warn"],
                               "variant": r["overall"] == "variant", "reps": len(reps),
                               "values": r["shorts"], "target": r["target"], "cue": r["cue"], "tip": r["tip"],
                               "severity": sev})
    priorities.sort(key=lambda p: (-p["severity"], order.get(p["id"], 99)))
    errors = [r["id"] for r in a.rows if r["overall"] == "fail"]
    borderline = [r["id"] for r in a.rows if r["overall"] == "warn"]

    def L_(en: str, uk: str) -> str:
        return uk if lang == "uk" else en

    warnings = []
    if body.view != ex.view:
        warnings.append(L_(f"Camera view looks like '{body.view}', this exercise is best filmed '{ex.view}'. "
                           "Checks for the other view are skipped.",
                           f"Ракурс схожий на '{body.view}', а для цієї вправи найкраще '{ex.view}'. "
                           "Перевірки для іншого ракурсу пропущено."))
    if det < 0.9 * n:
        warnings.append(L_(f"Body tracked in only {det}/{n} frames.", f"Тіло відстежено лише в {det}/{n} кадрах."))
    if not reps:
        warnings.append(L_("No complete reps found. Film the whole set from start to finish.",
                           "Не знайдено жодного повного повторення. Зніміть увесь підхід від початку до кінця."))
    if body.calib.height_assumed:
        warnings.append(L_(f"Height not given: assumed {body.calib.height_cm:.0f} cm for the cm scale (pass --height).",
                           f"Зріст не вказано: для масштабу в см взято {body.calib.height_cm:.0f} см (додайте --height)."))

    return {
        "exercise": ex.key, "exercise_name": a.name, "lang": lang,
        "variant": None if not a.variant else {"key": a.variant["key"], "name": tr(a.variant["name"], lang),
                                               "text": tr(a.variant["text"], lang)},
        "video": {"fps": round(track.fps, 2), "frames": n, "width": track.width, "height": track.height,
                  "duration_s": round(n / track.fps, 2)},
        "tracking": {"frames_with_pose": det, "frames": n, "coverage_pct": round(100.0 * det / max(n, 1), 1),
                     "landmarks_per_frame": 33, "segmentation_mask": track.masks is not None,
                     "low_back_from_mask": "lowback_mm" in a.s.extra,
                     "camera_side": body.side, "view": body.view, "facing": body.facing,
                     "shoulder_ratio": round(body.shoulder_ratio, 2)},
        "calibration": {"cm_per_px": round(body.calib.cm_per_px, 4), "height_cm": body.calib.height_cm,
                        "height_assumed": body.calib.height_assumed, "segments": body.calib.segments},
        "set": {"reps": len(reps), "score": set_score, "rep_scores": scores,
                "avg_speed_up": round(float(np.mean(mcvs)), 3) if mcvs else None,
                "best_mcv": round(max(mcvs), 3) if mcvs else None,
                "velocity_loss_pct": vloss, "peak_drop_pct": pdrop,
                "errors": errors, "borderline": borderline},
        "reps": [{**m, "phases": r.to_dict(), "checks": [c.to_dict() for c in res]}
                 for r, m, res in zip(reps, metrics, a.rep_checks)],
        "summary": a.rows,
        "priorities": priorities,
        "warnings": warnings,
        "setup_tip": tr(ex.setup_tip, lang),
        "description": tr(ex.description, lang) if ex.description else "",
    }
