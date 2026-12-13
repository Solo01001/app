"""Step 6: the written analysis (Markdown + JSON) and the charts (PNG).

Same structure as the original "Technique analysis": verdict, recognised
variant, how it was measured, next session (3 things), what each rep showed
(check x rep table with a conclusion) and what works.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .analyze import Analysis
from .exercises.base import STATUS_LABEL, tr

DOT = {"ok": "🟢", "warn": "🟠", "fail": "🔴", "variant": "🟣", "note": "⚪", "na": "—"}

TXT = {
    "en": {
        "title": "Technique analysis", "reps": "reps analysed, every frame", "avg": "average score out of 100",
        "variant": "recognised variant", "fix": "to fix", "errors": "errors", "error1": "error",
        "borderline": "borderline",
        "speed": "average speed up", "drop": "peak drops {d:.0f}% by rep {n}", "verdict": "Verdict",
        "each": "What each rep showed", "works": "What works", "next": "Next session: 3 things",
        "how": "How it was measured", "check": "Check", "rep": "Rep", "concl": "Conclusion", "element": "Element",
        "result": "Result", "norm": "Norm", "numbers": "Rep numbers", "warnings": "Warnings", "to": "to",
        "nothing": "Nothing to fix: keep the load and add a rep or 2.5 kg next time.",
        "q": [(90, "solid, repeatable technique."), (80, "good technique with a few things to tidy up."),
              (70, "decent technique, a couple of clear fixes."), (0, "technique needs work before adding load.")],
        "passes": "What passes: {x}.", "main_all": "The main error shows up in every rep: {x}.",
        "main_some": "The main error: {x}.", "border": "Borderline: {x}.",
        "how_text": [
            "MediaPipe Pose Landmarker (heavy) found the body in {det} of {n} frames: 33 points per frame plus a body mask.",
            "{mask}",
            "Each check has a rule: on target, borderline or fix (scored), or variant / note (measured, not scored). "
            "A rep's score is the average of its scored checks.",
            "Centimetres are scaled from the body in the frame (segment lengths as a share of {h}); speed comes from "
            "the bar's movement and the real frame times.",
            "One 2-D camera: roughly ±3-5° on angles and ±5-10% on cm and m/s; motion toward the camera is not visible.",
        ],
        "mask_yes": "The body mask gives the outline of the back, so the low-back curve is measured in every frame "
                    "against the start position.",
        "mask_no": "",
        "sideview": "{view}, {n} reps in one set.",
    },
    "uk": {
        "title": "Аналіз техніки", "reps": "повторень, кожен кадр", "avg": "середній бал зі 100",
        "variant": "розпізнаний варіант", "fix": "виправити", "errors": "помилки", "error1": "помилка",
        "borderline": "на межі",
        "speed": "сер. швидкість вгору", "drop": "пік падає на {d:.0f}% до {n}-го повт.", "verdict": "Висновок",
        "each": "Що показало кожне повторення", "works": "Що працює", "next": "Наступне тренування: 3 речі",
        "how": "Як це виміряно", "check": "Перевірка", "rep": "Повт.", "concl": "Висновок", "element": "Елемент",
        "result": "Результат", "norm": "Норма", "numbers": "Числа повторень", "warnings": "Попередження", "to": "до",
        "nothing": "Виправляти нічого: залиште вагу і додайте повторення або 2,5 кг наступного разу.",
        "q": [(90, "стабільна, повторювана техніка."), (80, "добра техніка, є що підчистити."),
              (70, "непогана техніка, кілька чітких виправлень."), (0, "техніку варто поправити, перш ніж додавати вагу.")],
        "passes": "Що в нормі: {x}.", "main_all": "Головна помилка повторюється щоразу: {x}.",
        "main_some": "Головна помилка: {x}.", "border": "На межі: {x}.",
        "how_text": [
            "MediaPipe Pose Landmarker (heavy) знайшов тіло в {det} з {n} кадрів: 33 точки на кадр плюс маска силуету.",
            "{mask}",
            "Кожна перевірка має правило: в нормі, на межі або виправити (оцінюється), або варіант / примітка "
            "(вимірюється, не оцінюється). Бал повторення — середнє його оцінених перевірок.",
            "Сантиметри масштабовано за тілом у кадрі (довжини сегментів як частка {h}); швидкість — з руху штанги "
            "і реального часу кадрів.",
            "Одна 2D-камера: приблизно ±3-5° для кутів і ±5-10% для см і м/с; рух до камери не видно.",
        ],
        "mask_yes": "Маска силуету дає контур спини, тому прогин поперека міряється на кожному кадрі відносно стартової "
                    "позиції.",
        "mask_no": "",
        "sideview": "{view}, {n} повт. в одному підході.",
    },
}
VIEW = {"en": {"side": "Filmed from the side", "front": "Filmed from the front"},
        "uk": {"side": "Знято збоку", "front": "Знято спереду"}}
UNITS = {"uk": {"m/s": "м/с", "s": "с", "cm": "см", "mm": "мм"}}


def _t(lang: str) -> dict:
    return TXT["uk" if lang == "uk" else "en"]


def _u(unit: str, lang: str) -> str:
    return UNITS.get(lang, {}).get(unit, unit)


def _short(a: Analysis, row: dict, k: int) -> str:
    return row["shorts"][k]


def value_range(a: Analysis, row: dict) -> str:
    """'-6 to +1 mm' style range of a check across reps (by value)."""
    t = _t(a.lang)
    vals = [(rc[[c.id for c in rc].index(row["id"])].value, k) for k, rc in enumerate(a.rep_checks)]
    vals = [(v, k) for v, k in vals if v is not None]
    if not vals:
        return "–"
    lo = min(vals)[1]
    hi = max(vals)[1]
    a_, b_ = row["shorts"][lo], row["shorts"][hi]
    if a_ == b_:
        return a_
    pa, pb = a_.rsplit(" ", 1), b_.rsplit(" ", 1)
    if len(pa) == 2 and len(pb) == 2 and pa[1] == pb[1] and not pa[1][0].isdigit():
        a_ = pa[0]
    return f"{a_} {t['to']} {b_}"


def verdict(a: Analysis) -> str:
    t, lang = _t(a.lang), a.lang
    st = a.report["set"]
    if not a.reps:
        return ""
    score = st["score"] or 0
    q = next(txt for lim, txt in t["q"] if score >= lim)
    parts = [q[0].upper() + q[1:]]
    ok = [r for r in a.rows if r["overall"] == "ok"]
    if ok:
        parts.append(t["passes"].format(x="; ".join(r["norm"] for r in ok[:3])))
    fails = [r for r in a.rows if r["overall"] == "fail"]
    if fails:
        r = fails[0]
        vals = ", ".join(r["shorts"])
        key = "main_all" if r["fail"] + r["warn"] == len(a.reps) else "main_some"
        parts.append(t[key].format(x=f"{r['name'].lower()} ({vals}; {r['target']})"))
    warns = [r for r in a.rows if r["overall"] == "warn"]
    if warns:
        parts.append(t["border"].format(x="; ".join(f"{r['name'].lower()} ({', '.join(r['shorts'])})" for r in warns[:3])))
    return " ".join(parts)


def next_steps(a: Analysis) -> list[tuple[str, str]]:
    """Up to 3 (headline, detail) pairs from the priorities."""
    out = []
    for p in a.report["priorities"]:
        if p["severity"] <= 0:
            continue
        head = p.get("tip") or p["name"]
        vals = ", ".join(p["values"])
        now = "зараз" if a.lang == "uk" else "now"
        aim = "ціль" if a.lang == "uk" else "aim"
        detail = f"{p['name']}: {now} {vals}, {aim} {p['target']}. {p['cue'] or ''}".strip()
        out.append((head, detail))
        if len(out) == 3:
            break
    return out


def write_json(a: Analysis, path: str | Path) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(a.report, ensure_ascii=False, indent=2, default=default), encoding="utf-8")
    return str(path)


def markdown(a: Analysis, video_name: str = "") -> str:
    r, t, lang = a.report, _t(a.lang), a.lang
    st, trk, cal = r["set"], r["tracking"], r["calibration"]
    out = [f"# {t['title']}: {a.name}", ""]
    meta = t["sideview"].format(view=VIEW[lang if lang == "uk" else "en"][a.body.view], n=st["reps"])
    if video_name:
        meta = f"`{video_name}` · {r['video']['duration_s']} s · " + meta
    out += [meta, ""]
    if r.get("description"):
        out += [f"_{r['description']}_", ""]
    if st["reps"]:
        line = [f"**{st['reps']}** {t['reps']}",
                f"**{st['score']}** {t['avg']} ({', '.join(str(s) for s in st['rep_scores'])})"]
        if r.get("variant"):
            line.append(f"**{r['variant']['name']}** — {t['variant']}")
        line.append(f"**{len(st['errors'])} + {len(st['borderline'])}** {t['fix']}: "
                    f"{len(st['errors'])} {t['error1'] if len(st['errors']) == 1 else t['errors']}, "
                    f"{len(st['borderline'])} {t['borderline']}")
        sp = f"**{st['avg_speed_up']:.2f} {_u('m/s', lang)}** {t['speed']}"
        if st.get("peak_drop_pct") is not None:
            sp += "; " + t["drop"].format(d=st["peak_drop_pct"], n=st["reps"])
        line.append(sp)
        out += [" · ".join(line), ""]
        out += [f"**{t['verdict']}:** {verdict(a)}", ""]
    if r.get("variant") and r["variant"]["key"] != "strict_press":
        out += [f"### {r['variant']['name']}", "", r["variant"]["text"], ""]
    if r["warnings"]:
        out += [f"**{t['warnings']}:**"] + [f"- {w}" for w in r["warnings"]] + [""]

    steps = next_steps(a)
    out += [f"## {t['next']}", ""]
    if not steps and a.reps:
        out.append(t["nothing"])
    for n, (head, detail) in enumerate(steps, 1):
        out.append(f"{n}. **{head}.** {detail}")
    out.append("")

    if a.rows:
        n = len(a.reps)
        out += [f"## {t['each']}", "",
                f"| {t['check']} | " + " | ".join(f"{t['rep']} {k + 1}" for k in range(n)) + f" | {t['concl']} |",
                "|---" * (n + 2) + "|"]
        for row in a.rows:
            out.append(f"| {row['name']} | " + " | ".join(row["shorts"]) +
                       f" | {DOT[row['overall']]} {row['conclusion']} |")
        out.append("")
        works = [row for row in a.rows if row["overall"] in ("ok", "variant")]
        if works:
            out += [f"## {t['works']}", "", f"| {t['element']} | {t['result']} | {t['norm']} |", "|---|---|---|"]
            for row in works:
                out.append(f"| {row['name']} | {value_range(a, row)} | {DOT[row['overall']]} {row['norm']} |")
            out.append("")

        nums = a.ex.numbers
        out += [f"## {t['numbers']}", "",
                f"| | " + " | ".join(f"{t['rep']} {k + 1}" for k in range(n)) + " |", "|---" * (n + 1) + "|"]
        for num in nums:
            vals = []
            for m in a.rep_metrics:
                v = m.get(num.key)
                vals.append("–" if v is None else num.fmt.format(v=v) + ("°" if num.unit == "°" else f" {_u(num.unit, lang)}"))
            out.append(f"| {tr(num.name, lang)} | " + " | ".join(vals) + " |")
        out.append(f"| Score | " + " | ".join(str(m.get("score", "–")) for m in a.rep_metrics) + " |")
        out.append("")

    used = [k for k, v in cal["segments"].items() if v["used"]]
    hcm = f"{cal['height_cm']:.0f} {_u('cm', lang)}"
    mask = t["mask_yes"] if trk.get("low_back_from_mask") else t["mask_no"]
    out += [f"## {t['how']}", ""]
    for s in t["how_text"]:
        s = s.format(det=trk["frames_with_pose"], n=trk["frames"], mask=mask, h=hcm)
        if s:
            out.append(f"- {s}")
    out += [f"- 1 px = {cal['cm_per_px']:.3f} cm ({', '.join(used) or '–'})", "", f"_{r['setup_tip']}_", ""]
    return "\n".join(out)


def write_markdown(a: Analysis, path: str | Path, video_name: str = "") -> str:
    Path(path).write_text(markdown(a, video_name), encoding="utf-8")
    return str(path)


def write_charts(a: Analysis, path: str | Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = a.body.t
    ph_col = {"pre": "#8b6ef6", "away": "#5dade2", "hold": "#f1c40f", "back": "#2ecc71"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [3, 2, 2]})
    ax = axes[0]
    ax.plot(t, a.signal, color="#1f9bd1", lw=2)
    for r in a.reps:
        spans = (((r.pre, r.start), "pre"), ((r.start, r.far_in), "away"), ((r.far_in, r.far_out), "hold"),
                 ((r.far_out, r.end), "back"))
        for (s0, s1), key in spans:
            if s1 > s0:
                ax.axvspan(t[s0], t[min(s1, len(t) - 1)], color=ph_col[key], alpha=0.18, lw=0)
        ax.text(t[r.far], a.signal[r.far], f" {r.index}", va="center", fontsize=10, weight="bold")
    ax.set_ylabel("bar height, cm")
    ax.set_title(f"{a.name}: {len(a.reps)} reps, scores {a.report['set']['rep_scores']}", loc="left")
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot(t, a.bar_v[:, 1] / 100.0, color="#34495e", lw=1.5)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_ylabel("bar speed, m/s")
    ax.set_xlabel("time, s")
    ax.grid(alpha=0.25)
    ax = axes[2]
    if a.rep_metrics:
        idx = [m["rep"] for m in a.rep_metrics]
        pk = [m["peak_v"] for m in a.rep_metrics]
        mc = [m["mcv"] for m in a.rep_metrics]
        ax.bar(np.array(idx) - 0.18, pk, width=0.36, color="#1f9bd1", label="peak")
        ax.bar(np.array(idx) + 0.18, mc, width=0.36, color="#9bb7d4", label="average")
        for i, p in zip(idx, pk):
            ax.text(i - 0.18, p, f"{p:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(idx)
        ax.set_ylim(0, max(pk) * 1.3)
        ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("speed up, m/s")
    ax.set_xlabel("rep")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
