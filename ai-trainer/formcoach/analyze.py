"""Step 4: per-rep metrics + checks -> one JSON-able set report."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .body import Body, build_body
from .exercises import get_exercise
from .exercises.base import Exercise, RepCtx, run_checks, tr
from .pose import PoseTrack
from .reps import Rep, segment_reps
from .signal import odd_window, savgol

STATUS_SCORE = {"ok": 1.0, "warn": 0.5, "fail": 0.0}


@dataclass
class Analysis:
    ex: Exercise
    track: PoseTrack
    body: Body
    bar: np.ndarray          # (N, 2) cm
    bar_v: np.ndarray        # (N, 2) cm/s
    signal: np.ndarray       # (N,) rep signal, cm
    reps: list[Rep]
    rep_metrics: list[dict]
    rep_checks: list[list]   # list[list[CheckResult]]
    report: dict
    lang: str


def grade(score: float) -> str:
    return "A" if score >= 0.9 else "B" if score >= 0.75 else "C" if score >= 0.6 else "D"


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
        "t_ecc": round(t_ecc, 2), "t_con": round(t_con, 2), "t_pause": round(hold, 2),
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
    bar = ex.bar_point(body)
    win = odd_window(body.fps, 0.2)
    bar = savgol(bar, win, 2)
    bar_v = savgol(bar, win, 2, deriv=1, dt=1.0 / body.fps)
    sig = ex.rep_signal(body, bar)
    reps = segment_reps(sig, body.fps, rest=ex.rest, min_rom=ex.min_rom_cm)

    metrics = [_rep_metrics(body, ex, r, bar, bar_v, sig) for r in reps]
    best = max((m["mcv"] for m in metrics), default=0.0)
    for m in metrics:
        m["pct_best"] = round(100.0 * m["mcv"] / best, 1) if best > 0 else None

    checks = []
    for r, m in zip(reps, metrics):
        ctx = RepCtx(body=body, ex=ex, rep=r, reps=reps, bar=bar, bar_v=bar_v, metrics=m)
        res = run_checks(ctx, lang)
        scored = [STATUS_SCORE[c.status] for c in res if c.status in STATUS_SCORE]
        m["score"] = round(100 * float(np.mean(scored)), 0) if scored else None
        m["grade"] = grade(np.mean(scored)) if scored else "-"
        checks.append(res)

    report = build_report(ex, track, body, reps, metrics, checks, lang)
    return Analysis(ex=ex, track=track, body=body, bar=bar, bar_v=bar_v, signal=sig, reps=reps,
                    rep_metrics=metrics, rep_checks=checks, report=report, lang=lang)


def build_report(ex: Exercise, track: PoseTrack, body: Body, reps, metrics, checks, lang) -> dict:
    det, n = track.coverage()
    mcvs = [m["mcv"] for m in metrics]
    vloss = None
    if len(mcvs) >= 2 and max(mcvs) > 0:
        vloss = round(100.0 * (max(mcvs) - mcvs[-1]) / max(mcvs), 1)

    # aggregate: which checks fail most often -> the coaching priorities
    agg = {}
    for rep_res in checks:
        for c in rep_res:
            a = agg.setdefault(c.id, {"id": c.id, "name": c.name, "counts": Counter(), "cue": None,
                                      "values": [], "unit": c.unit, "target": c.target})
            a["counts"][c.status] += 1
            if c.value is not None and c.status != "na":
                a["values"].append(round(float(c.value), 1))
            if c.cue and c.status in ("fail", "warn", "info"):
                a["cue"] = a["cue"] or c.cue
    priorities = []
    for a in agg.values():
        cnt = a["counts"]
        sev = 2 * cnt["fail"] + cnt["warn"]
        if sev > 0 or cnt["info"]:
            priorities.append({"id": a["id"], "name": a["name"], "fail": cnt["fail"], "warn": cnt["warn"],
                               "info": cnt["info"], "reps": len(checks), "values": a["values"],
                               "unit": a["unit"], "target": a["target"], "cue": a["cue"], "severity": sev})
    order = {c.id: k for k, c in enumerate(ex.checks)}      # checks are listed by importance
    priorities.sort(key=lambda p: (-p["severity"], order.get(p["id"], 99)))

    scores = [m["score"] for m in metrics if m.get("score") is not None]
    set_score = round(float(np.mean(scores)), 0) if scores else None
    warnings = []
    if body.view != ex.view:
        warnings.append({"en": f"Camera view looks like '{body.view}', this exercise expects '{ex.view}'. "
                               "Some checks may be unreliable.",
                         "uk": f"Ракурс схожий на '{body.view}', а для цієї вправи потрібен '{ex.view}'. "
                               "Частина перевірок може бути неточною."}[lang if lang == "uk" else "en"])
    if det < 0.9 * n:
        warnings.append({"en": f"Body tracked in only {det}/{n} frames.",
                         "uk": f"Тіло відстежено лише в {det}/{n} кадрах."}[lang if lang == "uk" else "en"])
    if not reps:
        warnings.append({"en": "No complete reps found. Film the whole set from the side, start to finish.",
                         "uk": "Не знайдено жодного повного повторення. Зніміть увесь підхід збоку від початку до кінця."}[
            lang if lang == "uk" else "en"])
    if body.calib.height_assumed:
        warnings.append({"en": f"Height not given: assumed {body.calib.height_cm:.0f} cm for the cm scale (pass --height).",
                         "uk": f"Зріст не вказано: для масштабу в см взято {body.calib.height_cm:.0f} см (додайте --height)."}[
            lang if lang == "uk" else "en"])

    return {
        "exercise": ex.key, "exercise_name": tr(ex.name, lang), "lang": lang,
        "video": {"fps": round(track.fps, 2), "frames": n, "width": track.width, "height": track.height,
                  "duration_s": round(n / track.fps, 2)},
        "tracking": {"frames_with_pose": det, "frames": n, "coverage_pct": round(100.0 * det / max(n, 1), 1),
                     "landmarks_per_frame": 33, "segmentation_mask": track.masks is not None,
                     "camera_side": body.side, "view": body.view, "facing": body.facing,
                     "shoulder_ratio": round(body.shoulder_ratio, 2)},
        "calibration": {"cm_per_px": round(body.calib.cm_per_px, 4), "height_cm": body.calib.height_cm,
                        "height_assumed": body.calib.height_assumed, "segments": body.calib.segments},
        "set": {"reps": len(reps), "velocity_loss_pct": vloss,
                "best_mcv": round(max(mcvs), 3) if mcvs else None,
                "score": set_score, "grade": grade(set_score / 100) if set_score is not None else "-"},
        "reps": [{**m, "phases": r.to_dict(), "checks": [c.to_dict() for c in res]}
                 for r, m, res in zip(reps, metrics, checks)],
        "priorities": priorities,
        "warnings": warnings,
        "setup_tip": tr(ex.setup_tip, lang),
    }
