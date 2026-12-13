"""Step 6: write the rep-by-rep report (Markdown + JSON) and the charts (PNG)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .analyze import Analysis

UNITS = {"cm": {"uk": "см"}, "s": {"uk": "с"}, "x": {"uk": "×", "en": "×"}}
ICON = {"ok": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️", "na": "—"}

TXT = {
    "en": {
        "title": "AI Form Coach report", "summary": "Summary", "reps": "Reps", "grade": "Set grade",
        "best": "Best rep speed (MCV)", "vloss": "Velocity loss (best → last rep)", "tracking": "Body tracking",
        "frames": "frames", "view": "Camera view / side", "scale": "Scale", "fix": "What to fix first",
        "none": "Nothing flagged. Clean set.", "measured": "Measured", "target": "Target", "cue": "Cue",
        "rep": "Rep", "tempo": "Tempo", "ecc": "eccentric", "pause": "pause", "con": "concentric",
        "rom": "range", "mcv": "mean concentric velocity", "peak": "peak", "check": "Check",
        "status": "Status", "byrep": "Rep by rep", "how": "How this was measured",
        "warnings": "Warnings", "of": "of", "assumed": "assumed", "seg": "from segments",
        "u_ms": "m/s", "u_s": "s", "u_cm": "cm", "lm": "landmarks",
        "how_text": [
            "Pose: MediaPipe Pose Landmarker Heavy, 33 body landmarks + body mask per frame.",
            "NumPy: gap filling and Savitzky-Golay smoothing, joint angles, bar position and speed.",
            "Scale: pixels → cm from body-segment proportions of standing height ({h}).",
            "Reps: bar height against the shoulder line, split with hysteresis into phases.",
            "Limits: one 2-D camera. Expect roughly ±3-5° on angles and ±5-10% on cm and m/s. "
            "Out-of-plane motion (e.g. elbow flare in a side view) is not visible.",
        ],
    },
    "uk": {
        "title": "Звіт AI-тренера", "summary": "Підсумок", "reps": "Повторень", "grade": "Оцінка підходу",
        "best": "Найкраща швидкість (MCV)", "vloss": "Втрата швидкості (найкраще → останнє)",
        "tracking": "Відстеження тіла", "frames": "кадрів", "view": "Ракурс / сторона", "scale": "Масштаб",
        "fix": "Що виправити насамперед", "none": "Зауважень немає. Чистий підхід.", "measured": "Виміряно",
        "target": "Норма", "cue": "Підказка", "rep": "Повторення", "tempo": "Темп", "ecc": "негатив",
        "pause": "пауза", "con": "позитив", "rom": "амплітуда", "mcv": "середня швидкість позитиву",
        "peak": "пік", "check": "Перевірка", "status": "Статус", "byrep": "Повторення за повторенням",
        "how": "Як це виміряно", "warnings": "Попередження", "of": "з", "assumed": "припущено",
        "seg": "за сегментами", "u_ms": "м/с", "u_s": "с", "u_cm": "см", "lm": "точки",
        "how_text": [
            "Поза: MediaPipe Pose Landmarker Heavy, 33 точки тіла + маска силуету на кожен кадр.",
            "NumPy: заповнення пропусків і згладжування Савіцкого-Голея, кути суглобів, положення і швидкість штанги.",
            "Масштаб: пікселі → см за пропорціями сегментів тіла від зросту ({h}).",
            "Повторення: висота штанги відносно лінії плечей, розбиття на фази з гістерезисом.",
            "Обмеження: одна 2D-камера. Похибка приблизно ±3-5° для кутів і ±5-10% для см і м/с. "
            "Рух поза площиною кадру (напр. розведення ліктів при зйомці збоку) не видно.",
        ],
    },
}


def _t(lang: str) -> dict:
    return TXT["uk" if lang == "uk" else "en"]


def write_json(a: Analysis, path: str | Path) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(a.report, ensure_ascii=False, indent=2, default=default), encoding="utf-8")
    return str(path)


def markdown(a: Analysis, video_name: str = "") -> str:
    r, t = a.report, _t(a.lang)
    st, trk, cal = r["set"], r["tracking"], r["calibration"]
    out = [f"# {t['title']}: {r['exercise_name']}", ""]
    if video_name:
        out += [f"`{video_name}` · {r['video']['duration_s']} s · {r['video']['fps']} fps · "
                f"{r['video']['width']}×{r['video']['height']}", ""]
    out += [f"## {t['summary']}", "",
            f"- **{t['reps']}:** {st['reps']}",
            f"- **{t['grade']}:** {st['grade']} ({st['score']:.0f}/100)" if st["score"] is not None else f"- **{t['grade']}:** –",
            f"- **{t['best']}:** {st['best_mcv']:.2f} {t['u_ms']}" if st["best_mcv"] else f"- **{t['best']}:** –"]
    if st["velocity_loss_pct"] is not None:
        out.append(f"- **{t['vloss']}:** {st['velocity_loss_pct']:.0f}%")
    out.append(f"- **{t['tracking']}:** {trk['frames_with_pose']}/{trk['frames']} {t['frames']} "
               f"({trk['coverage_pct']:.0f}%), 33 {t['lm']}")
    out.append(f"- **{t['view']}:** {trk['view']} / {trk['camera_side']}")
    used = [k for k, v in cal["segments"].items() if v["used"]]
    hcm = f"{cal['height_cm']:.0f} {t['u_cm']}" + (f" ({t['assumed']})" if cal["height_assumed"] else "")
    out.append(f"- **{t['scale']}:** 1 px = {cal['cm_per_px']:.3f} {t['u_cm']}, {t['seg']}: {', '.join(used) or '–'}; {hcm}")
    if r["warnings"]:
        out += ["", f"**{t['warnings']}:**"] + [f"- {w}" for w in r["warnings"]]

    out += ["", f"## {t['fix']}", ""]
    pr = [p for p in r["priorities"] if p["severity"] > 0]
    if not pr:
        out.append(t["none"])
    for k, p in enumerate(pr, 1):
        vals = ", ".join(f"{v:g}" for v in p["values"])
        out.append(f"{k}. **{p['name']}** — {p['fail'] + p['warn']}/{p['reps']} "
                   f"({p['fail']}❌ {p['warn']}⚠️). {t['measured']}: {vals} {UNITS.get(p['unit'], {}).get(a.lang, p['unit'])}; {t['target']}: {p['target']}.  ")
        if p["cue"]:
            out.append(f"   {t['cue']}: {p['cue']}")
    info = [p for p in r["priorities"] if p["severity"] == 0 and p["info"]]
    for p in info:
        out.append(f"- ℹ️ **{p['name']}**: {p['cue']}")

    out += ["", f"## {t['byrep']}", ""]
    for rep in r["reps"]:
        out += [f"### {t['rep']} {rep['rep']} — {rep['grade']} ({rep['score']:.0f}/100)" if rep["score"] is not None
                else f"### {t['rep']} {rep['rep']}", "",
                f"{t['tempo']}: {t['ecc']} {rep['t_ecc']:.2f} {t['u_s']} · {t['pause']} {rep['t_pause']:.2f} {t['u_s']} · "
                f"{t['con']} {rep['t_con']:.2f} {t['u_s']} · {t['rom']} {rep['rom_cm']:.0f} {t['u_cm']} · "
                f"{t['mcv']} {rep['mcv']:.2f} {t['u_ms']} ({rep['pct_best'] or 0:.0f}%) · {t['peak']} {rep['peak_v']:.2f} {t['u_ms']}", "",
                f"| {t['check']} | {t['status']} | {t['measured']} | {t['target']} | {t['cue']} |",
                "|---|---|---|---|---|"]
        for c in rep["checks"]:
            out.append(f"| {c['name']} | {ICON[c['status']]} | {c['detail']} | {c['target']} | {c['cue'] or ''} |")
        out.append("")
    out += [f"## {t['how']}", ""] + [f"- {s.format(h=hcm)}" for s in t["how_text"]]
    out += ["", f"_{r['setup_tip']}_", ""]
    return "\n".join(out)


def write_markdown(a: Analysis, path: str | Path, video_name: str = "") -> str:
    Path(path).write_text(markdown(a, video_name), encoding="utf-8")
    return str(path)


def write_charts(a: Analysis, path: str | Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = a.body.t
    ph_col = {"away": "#5dade2", "hold": "#f1c40f", "back": "#2ecc71"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [3, 2, 2]})
    ax = axes[0]
    ax.plot(t, a.signal, color="#ff9933", lw=2)
    for r in a.reps:
        for (s0, s1), key in (((r.start, r.far_in), "away"), ((r.far_in, r.far_out), "hold"), ((r.far_out, r.end), "back")):
            ax.axvspan(t[s0], t[min(s1, len(t) - 1)], color=ph_col[key], alpha=0.18, lw=0)
        ax.text(t[r.far], a.signal[r.far], f" {r.index}", va="center", fontsize=10, weight="bold")
    ax.set_ylabel("bar height vs ref, cm")
    ax.set_title(f"{a.report['exercise_name']}: {len(a.reps)} reps", loc="left")
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot(t, a.bar_v[:, 1] / 100.0, color="#34495e", lw=1.5)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("bar vertical speed, m/s")
    ax.set_xlabel("time, s")
    ax.grid(alpha=0.25)
    ax = axes[2]
    if a.rep_metrics:
        idx = [m["rep"] for m in a.rep_metrics]
        mcv = [m["mcv"] for m in a.rep_metrics]
        cols = ["#2ecc71" if (m["pct_best"] or 0) >= 80 else "#f1c40f" if (m["pct_best"] or 0) >= 65 else "#e74c3c"
                for m in a.rep_metrics]
        ax.bar(idx, mcv, color=cols)
        for i, m in zip(idx, a.rep_metrics):
            ax.text(i, m["mcv"], f"{m['mcv']:.2f}\n{m['pct_best']:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(idx)
        ax.set_ylim(0, max(mcv) * 1.35)
    ax.set_ylabel("mean concentric velocity, m/s")
    ax.set_xlabel("rep")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
