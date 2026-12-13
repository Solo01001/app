"""The two-page "Technique analysis" report as one self-contained HTML file.

Laid out like the original: a grid-paper header with one score gauge per rep
(ticks coloured by each check's status), a stats row, the verdict, the
recognised variant and how it was measured, "Next session: 3 things", then
"What each rep showed" (check x rep, with a conclusion) and "What works".
Prints to two A4 pages (Ctrl+P -> PDF).
"""
from __future__ import annotations

import base64
import html
import math
from pathlib import Path

from .analyze import Analysis
from .exercises.base import STATUS_LABEL, tr
from .report import VIEW, _t, _u, next_steps, value_range, verdict

COL = {"ok": "#2f9e7e", "warn": "#d99a2b", "fail": "#d2456b", "variant": "#6e55e0", "note": "#9aa0ab",
       "na": "#c9ccd3", "pending": "#c9ccd3"}

H = {
    "en": {"title": "Technique analysis", "what": "What each rep showed", "works": "What works",
           "side_note": {"side": "Side view only. Angles and scores come straight from the pose.",
                         "front": "Front view only. Angles and scores come straight from the pose."},
           "variant_t": "Recognised variant: {v}", "how": "How it was measured", "coach": "Coach's notes (Claude)",
           "chart": "Set timeline", "rep": "rep", "made": "Made with formcoach"},
    "uk": {"title": "Аналіз техніки", "what": "Що показало кожне повторення", "works": "Що працює",
           "side_note": {"side": "Лише вид збоку. Кути й бали — прямо з пози.",
                         "front": "Лише вид спереду. Кути й бали — прямо з пози."},
           "variant_t": "Розпізнаний варіант: {v}", "how": "Як це виміряно", "coach": "Нотатки тренера (Claude)",
           "chart": "Хронологія підходу", "rep": "повт.", "made": "Зроблено formcoach"},
}

CSS = """
@page { size: A4; margin: 12mm; }
* { box-sizing: border-box; }
body { margin: 0; background: #e9e7e1; color: #1f2336; font: 15px/1.5 Inter, "Segoe UI", Roboto, "Helvetica Neue",
  Arial, sans-serif; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.page { max-width: 960px; margin: 24px auto; background: #faf9f6; border-radius: 22px; overflow: hidden;
  box-shadow: 0 8px 30px rgba(0,0,0,.08); }
.head { position: relative; padding: 34px 40px 26px; border-bottom: 3px solid #1f2336;
  background-color: #ecebe3; background-image: linear-gradient(#dcdcd2 1px, transparent 1px),
  linear-gradient(90deg, #dcdcd2 1px, transparent 1px); background-size: 22px 22px; }
h1 { font-size: 44px; line-height: 1.05; margin: 0 0 22px; letter-spacing: -0.5px; font-weight: 800; }
.head-row { display: flex; gap: 28px; align-items: center; justify-content: space-between; }
.head-text { max-width: 44%; }
.head-text b { font-weight: 600; display: block; margin-bottom: 6px; }
.head-text span { color: #5d6275; }
.gauges { display: flex; gap: 6px; }
.body { padding: 26px 40px 34px; }
.stats { display: grid; gap: 0; border-bottom: 1px solid #d7d6d1; padding-bottom: 18px; }
.stat { padding: 0 16px; border-left: 1px solid #d7d6d1; }
.stat:first-child { border-left: 0; padding-left: 0; }
.stat .big { font-size: 34px; font-weight: 800; line-height: 1.15; letter-spacing: -0.5px; white-space: nowrap; }
.stat .big.text { font-size: 28px; white-space: normal; }
.stat .small { color: #5d6275; font-size: 13.5px; line-height: 1.35; }
.verdict { font-size: 18px; line-height: 1.6; margin: 22px 0 26px; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; margin-bottom: 26px; }
.col h3 { font-size: 18px; margin: 0 0 10px; padding-top: 12px; border-top: 4px solid #1f2336; }
.col.variant h3 { border-color: #6e55e0; color: #6e55e0; }
.col p { margin: 0 0 10px; color: #2c3146; font-size: 15px; }
.next { border-top: 3px solid #e7784a; padding-top: 16px; }
.next h3 { margin: 0 0 12px; font-size: 18px; }
.step { display: flex; gap: 18px; align-items: baseline; margin: 0 0 12px; }
.step .n { color: #e7784a; font-size: 30px; font-weight: 800; width: 22px; }
.step b { font-weight: 700; }
h2 { font-size: 26px; margin: 8px 0 6px; }
.sub { color: #5d6275; margin: 0 0 14px; font-size: 14px; }
table { width: 100%; border-collapse: collapse; margin-bottom: 30px; font-size: 14.5px; }
th { text-align: left; font-weight: 600; padding: 10px 10px; border-bottom: 2px solid #1f2336; }
td { padding: 10px 10px; border-bottom: 1px solid #dddcd6; vertical-align: top; }
td.v { white-space: nowrap; }
td.name { font-weight: 600; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 7px; vertical-align: 1px; }
td.concl b { font-weight: 700; }
td.norm { color: #5d6275; }
.notes { background: #f1efe9; border-radius: 12px; padding: 14px 18px; margin-bottom: 26px; white-space: pre-wrap; }
.warn { color: #9a5b12; font-size: 13.5px; }
.chart img { width: 100%; border-radius: 10px; }
.foot { color: #9aa0ab; font-size: 12px; margin-top: 10px; }
.break { page-break-before: always; break-before: page; }
@media print { body { background: #fff; } .page { margin: 0; box-shadow: none; border-radius: 0; } }
"""


def _gauge(score, statuses, label) -> str:
    r, cx, cy, size = 52, 80, 80, 160
    ticks = []
    n = max(len(statuses), 1)
    for k, st in enumerate(statuses):
        a = -math.pi / 2 + 2 * math.pi * k / n
        x1, y1 = cx + math.cos(a) * (r + 9), cy + math.sin(a) * (r + 9)
        x2, y2 = cx + math.cos(a) * (r + 24), cy + math.sin(a) * (r + 24)
        ticks.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{COL[st]}" '
                     f'stroke-width="6" stroke-linecap="butt"/>')
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">{"".join(ticks)}'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#faf9f6" stroke="#1f2336" stroke-width="4"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r - 7}" fill="none" stroke="#1f2336" stroke-width="1.2"/>'
            f'<text x="{cx}" y="{cy + 8}" text-anchor="middle" font-size="36" font-weight="800" '
            f'fill="#1f2336">{score if score is not None else "–"}</text>'
            f'<text x="{cx}" y="{cy + 28}" text-anchor="middle" font-size="13" fill="#1f2336">{html.escape(label)}</text>'
            f'</svg>')


def _e(s) -> str:
    return html.escape(str(s))


def render_html(a: Analysis, coach_md: str | None = None, charts_png: str | None = None) -> str:
    lang = a.lang if a.lang in H else "en"
    h, t = H[lang], _t(lang)
    r = a.report
    st = r["set"]
    name = a.name
    title = f"{h['title']}: {name.lower() if lang == 'en' else name}"
    sub = t["sideview"].format(view=VIEW[lang][a.body.view], n=st["reps"])
    gauges = "".join(_gauge(m.get("score"), [c.status for c in rc], f"{h['rep']} {m['rep']}")
                     for m, rc in zip(a.rep_metrics, a.rep_checks))

    stats = [(st["reps"], t["reps"], "#1f2336")]
    stats.append((st["score"] if st["score"] is not None else "–",
                  f"{t['avg']} ({', '.join(str(s) for s in st['rep_scores'])})", "#1f2336"))
    if r.get("variant"):
        stats.append((r["variant"]["name"], t["variant"], "#6e55e0"))
    ne, nb = len(st["errors"]), len(st["borderline"])
    stats.append((f'<span style="color:{COL["fail"]}">{ne}</span> + <span style="color:{COL["warn"]}">{nb}</span>',
                  f"{t['fix']}: {ne} {t['error1'] if ne == 1 else t['errors']}, {nb} {t['borderline']}", None))
    if st.get("avg_speed_up") is not None:
        lab = t["speed"] + (("; " + t["drop"].format(d=st["peak_drop_pct"], n=st["reps"]))
                            if st.get("peak_drop_pct") is not None else "")
        stats.append((f"{st['avg_speed_up']:.2f} {_u('m/s', lang)}", lab, "#1f2336"))
    stats_html = "".join(
        f'<div class="stat"><div class="big{" text" if c == "#6e55e0" else ""}"' + (f' style="color:{c}"' if c else "")
        + f'>{big if c is None else _e(big)}</div>'
        f'<div class="small">{_e(small)}</div></div>' for big, small, c in stats)

    # variant / how measured columns
    cols = []
    if r.get("variant") and r["variant"]["key"] != "strict_press":
        cols.append(f'<div class="col variant"><h3>{_e(h["variant_t"].format(v=r["variant"]["name"]))}</h3>'
                    f'<p>{_e(r["variant"]["text"])}</p></div>')
    trk, cal = r["tracking"], r["calibration"]
    mask = t["mask_yes"] if trk.get("low_back_from_mask") else ""
    how = [s.format(det=trk["frames_with_pose"], n=trk["frames"], mask=mask, h=f"{cal['height_cm']:.0f} {_u('cm', lang)}")
           for s in t["how_text"]]
    how_html = "".join(f"<p>{_e(s)}</p>" for s in how if s)
    cols.append(f'<div class="col"><h3>{_e(h["how"])}</h3>{how_html}</div>')
    if len(cols) == 1:
        warn_html = "".join(f"<p class='warn'>{_e(w)}</p>" for w in r["warnings"])
        cols.insert(0, f'<div class="col"><h3>{_e(t["warnings"] if r["warnings"] else name)}</h3>'
                       f'{warn_html or "<p>" + _e(r.get("setup_tip", "")) + "</p>"}</div>')

    steps = next_steps(a)
    steps_html = "".join(f'<div class="step"><div class="n">{k}</div><div><b>{_e(hd)}.</b> {_e(dt)}</div></div>'
                         for k, (hd, dt) in enumerate(steps, 1)) or f"<p>{_e(t['nothing'])}</p>"

    n = len(a.reps)
    head_cells = "".join(f"<th>{_e(t['rep'])} {k + 1}</th>" for k in range(n))
    rows_html = ""
    for row in a.rows:
        label = tr(STATUS_LABEL[row["overall"]], lang)
        concl = row["conclusion"]
        rest = concl[len(label):] if concl.startswith(label) else ", " + concl
        rows_html += (f'<tr><td class="name">{_e(row["name"])}</td>'
                      + "".join(f'<td class="v">{_e(v)}</td>' for v in row["shorts"])
                      + f'<td class="concl"><span class="dot" style="background:{COL[row["overall"]]}"></span>'
                        f'<b>{_e(label)}</b>{_e(rest)}</td></tr>')
    works = [row for row in a.rows if row["overall"] in ("ok", "variant")]
    works_html = "".join(
        f'<tr><td class="name">{_e(row["name"])}</td><td>{_e(value_range(a, row))}</td>'
        f'<td class="norm">{_e(row["norm"])}</td><td><span class="dot" style="background:{COL[row["overall"]]}"></span></td></tr>'
        for row in works)

    notes = f'<h2>{_e(h["coach"])}</h2><div class="notes">{_e(coach_md)}</div>' if coach_md else ""
    chart = ""
    if charts_png and Path(charts_png).exists():
        b64 = base64.b64encode(Path(charts_png).read_bytes()).decode()
        chart = f'<h2>{_e(h["chart"])}</h2><div class="chart"><img alt="" src="data:image/png;base64,{b64}"></div>'
    warnings = "".join(f"<p class='warn'>⚠ {_e(w)}</p>" for w in r["warnings"])

    return f"""<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)}</title><style>{CSS}</style></head>
<body><div class="page">
<div class="head"><h1>{_e(h['title'])}:<br>{_e(name.lower() if lang == 'en' else name)}</h1>
<div class="head-row"><div class="head-text"><b>{_e(sub)}</b><span>{_e(r.get('description', ''))}</span></div>
<div class="gauges">{gauges}</div></div></div>
<div class="body">
<div class="stats" style="grid-template-columns: repeat({len(stats)}, 1fr)">{stats_html}</div>
<p class="verdict"><b>{_e(t['verdict'])}:</b> {_e(verdict(a))}</p>
{warnings}
<div class="cols">{''.join(cols)}</div>
<div class="next"><h3>{_e(t['next'])}</h3>{steps_html}</div>
<div class="break"></div>
<h2>{_e(h['what'])}</h2><p class="sub">{_e(h['side_note'][a.body.view])}</p>
<table><thead><tr><th>{_e(t['check'])}</th>{head_cells}<th>{_e(t['concl'])}</th></tr></thead><tbody>{rows_html}</tbody></table>
<h2>{_e(h['works'])}</h2>
<table><thead><tr><th>{_e(t['element'])}</th><th>{_e(t['result'])}</th><th>{_e(t['norm'])}</th><th></th></tr></thead>
<tbody>{works_html}</tbody></table>
{notes}{chart}
<p class="foot">{_e(h['made'])} · MediaPipe Pose Landmarker Heavy · NumPy · OpenCV</p>
</div></div></body></html>"""


def write_html(a: Analysis, path: str | Path, coach_md: str | None = None, charts_png: str | None = None) -> str:
    Path(path).write_text(render_html(a, coach_md, charts_png), encoding="utf-8")
    return str(path)
