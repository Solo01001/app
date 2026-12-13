"""Barbell squat, filmed from the side (depth, bar over mid-foot) or the front (knees, hips, bar level)."""
from __future__ import annotations

import numpy as np

from .. import measures as M
from .base import (Check, Exercise, Live, Number, Outcome, RepCtx, SetCtx, floor_y, lowering_check, outcome_ge,
                   outcome_le, speed_note)

SIDE, FRONT = ("side",), ("front",)


def _bar(body):
    if body.view == "front":
        return body.mid("shoulder").copy()
    return body.j("shoulder").copy()          # bar sits on the upper back, ~ over the shoulder joint


def _signal(body, bar):
    return bar[:, 1] - floor_y(body)


def prepare(s: SetCtx) -> None:
    tilt = M.shoulder_tilt(s.body)
    tops = [tilt[max(0, r.start - s.frames(0.3)):r.start + 1] for r in s.reps]
    s.extra["standing_shoulder_tilt"] = float(np.median(np.concatenate(tops))) if tops else float(np.median(tilt))
    for r, m in zip(s.reps, s.metrics):
        b = s.body
        m["depth_cm"] = round(float(b.j("knee")[r.far, 1] - b.j("hip")[r.far, 1]), 1)
        m["knee_bottom"] = round(float(M.knee(b)[r.far]), 0)


def depth(c: RepCtx) -> Outcome:
    return outcome_ge(c.metrics["depth_cm"], 0.0, -6.0, "shallow")


def over_midfoot(c: RepCtx) -> Outcome:
    if not c.visible("ankle") or not c.visible("heel"):
        return Outcome("na")
    dx = M.bar_vs_midfoot(c.body, c.bar)[c.whole]
    d = float(dx[int(np.argmax(np.abs(dx)))])
    o = outcome_le(abs(d), 6.0, 10.0, "front" if d > 0 else "behind")
    o.value = d
    return o


def torso(c: RepCtx) -> Outcome:
    lean = float(M.torso_lean(c.body)[c.rep.far])
    st, sc = ("ok", 100.0) if lean <= 45 else ("warn", 85.0)
    return Outcome(st, lean, {}, None if st == "ok" else "lean", sc)


def heels(c: RepCtx) -> Outcome:
    if not c.visible("heel", sl=c.whole):
        return Outcome("na")
    hy = c.j("heel")[:, 1]
    if c.visible("foot_index", sl=c.whole):
        hy = hy - c.j("foot_index")[:, 1]     # heel relative to the toes: cancels whole-foot tracking jitter
    base = float(np.median(hy[c.win(c.rep.start - c.frames(0.3), c.rep.start + 1)]))
    return outcome_le(float(np.max(hy[c.whole]) - base), 2.5, 4.5, "lift")


def hips_first(c: RepCtx) -> Outcome:
    s = c.con
    n = max(2, int(0.4 * (s.stop - s.start)))
    a, b = s.start, s.start + n
    hip_rise = float(c.j("hip")[b, 1] - c.j("hip")[a, 1])
    sh_rise = float(c.j("shoulder")[b, 1] - c.j("shoulder")[a, 1])
    return outcome_le(hip_rise / max(sh_rise, 0.5), 1.4, 1.8, "goodmorning")


def lockout(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    hip = float(np.max(M.hip(c.body)[w]))
    knee = float(np.max(M.knee(c.body)[w]))
    return outcome_ge(min(hip, knee), 165.0, 155.0, "soft", {"hip": hip, "knee": knee})


def bar_path(c: RepCtx) -> Outcome:
    x = c.bar[c.whole, 0]
    return outcome_le(float(np.max(x) - np.min(x)), 6.0, 10.0, "drift")


# front view
def knees_track(c: RepCtx) -> Outcome:
    return outcome_ge(float(np.min(M.knees_vs_feet(c.body)[c.whole])), -3.0, -7.0, "cave")


def hips_centre(c: RepCtx) -> Outcome:
    h = M.hips_off_centre(c.body)[c.whole]
    v = float(h[int(np.argmax(np.abs(h)))])
    o = outcome_le(abs(v), 3.0, 6.0, "shift")
    o.value = v
    return o


def bar_level(c: RepCtx) -> Outcome:
    t = M.shoulder_tilt(c.body)[c.whole] - c.s.extra["standing_shoulder_tilt"]
    return outcome_le(float(np.max(np.abs(t))), 3.0, 6.0, "tilt")


SQUAT = Exercise(
    key="squat", name={"en": "Back squat", "uk": "Присідання зі штангою"},
    view="side", rest="high", concentric="back", lockout_at="rest",
    tabs=[(("away",), {"en": "descent", "uk": "спуск"}), (("hold",), {"en": "bottom", "uk": "низ"}),
          (("back",), {"en": "drive", "uk": "підйом"}), (("rest", "pre"), {"en": "stand", "uk": "стійка"})],
    bar_point=_bar, rep_signal=_signal, min_rom_cm=12.0, prepare=prepare,
    chart={"en": "Bar height above the floor", "uk": "Висота штанги над підлогою"},
    description={"en": "Works the quads, glutes and adductors; the back and core keep the torso stable under the bar.",
                 "uk": "Працюють квадрицепси, сідниці й привідні м'язи; спина і кор тримають корпус стабільним під штангою."},
    setup_tip={"en": "Side view: camera at hip height, 3-4 m away, feet visible. Front view checks knees and hips.",
               "uk": "Збоку: камера на рівні таза, 3-4 м, ступні в кадрі. Спереду перевіряються коліна і таз."},
    checks=[
        Check("depth", {"en": "Depth", "uk": "Глибина"},
              {"en": "hip {v:+.0f} cm vs knee at the bottom (+ = below)", "uk": "таз {v:+.0f} см відносно коліна внизу (+ = нижче)"},
              {"en": "hip at/below knee", "uk": "таз на рівні коліна або нижче"},
              {"shallow": {"en": "Squat is above parallel. Sit down until the hip crease is below the top of the knee.",
                           "uk": "Присід вище паралелі. Опускайтесь, поки згин стегна не буде нижче верху коліна."}},
              depth, unit="cm", at="far_in", fmt="{v:+.0f} cm",
              norm={"en": "hip crease below the knee", "uk": "згин стегна нижче коліна"},
              tip={"en": "Sit lower: hips below the knees", "uk": "Сідайте нижче: таз нижче колін"}),
        Check("over_midfoot", {"en": "Bar over mid-foot", "uk": "Штанга над серединою стопи"},
              {"en": "max {v:+.0f} cm from mid-foot", "uk": "макс. {v:+.0f} см від середини стопи"},
              {"en": "±6 cm", "uk": "±6 см"},
              {"front": {"en": "Bar drifts toward the toes. Keep weight over mid-foot, chest up out of the hole.",
                         "uk": "Штанга зміщується до носків. Вага на середині стопи, груди вгору."},
               "behind": {"en": "Bar drifts behind mid-foot. Sit down between the heels, not back.",
                          "uk": "Штанга позаду середини стопи. Сідайте вниз між п'ят, а не назад."}},
              over_midfoot, unit="cm", views=SIDE, fmt="{v:+.0f} cm",
              norm={"en": "bar stays over the middle of the foot", "uk": "штанга над серединою стопи"},
              tip={"en": "Weight over mid-foot", "uk": "Вага на середині стопи"}),
        Check("torso", {"en": "Torso angle", "uk": "Нахил корпусу"},
              {"en": "torso {v:.0f}° from vertical at the bottom", "uk": "корпус {v:.0f}° від вертикалі внизу"},
              {"en": "≤ 45° (high-bar)", "uk": "≤ 45° (high-bar)"},
              {"lean": {"en": "Strong forward lean. Fine for low-bar; otherwise brace harder and keep the chest up.",
                        "uk": "Сильний нахил уперед. Нормально для low-bar; інакше сильніше тримайте корпус і груди вгору."}},
              torso, unit="°", views=SIDE, at="far_in", fmt="{v:.0f}°",
              norm={"en": "chest up, torso within 45°", "uk": "груди вгору, корпус до 45°"}),
        Check("heels", {"en": "Heels down", "uk": "П'яти на підлозі"},
              {"en": "heel rose {v:.1f} cm", "uk": "п'ята піднялась на {v:.1f} см"},
              {"en": "≤ 2.5 cm", "uk": "≤ 2.5 см"},
              {"lift": {"en": "Heels come up. Push through the whole foot; try lifting shoes or ankle mobility work.",
                        "uk": "П'яти відриваються. Тисніть всією стопою; спробуйте штангетки або роботу над гомілкостопом."}},
              heels, unit="cm", views=SIDE, fmt="{v:.1f} cm",
              norm={"en": "whole foot on the floor", "uk": "вся стопа на підлозі"},
              tip={"en": "Heels down", "uk": "П'яти на підлогу"}),
        Check("hips_first", {"en": "Hips vs chest out of the hole", "uk": "Таз і груди на підйомі"},
              {"en": "hips rose {v:.1f}x faster than shoulders", "uk": "таз піднімався в {v:.1f} раза швидше за плечі"},
              {"en": "≤ 1.4x", "uk": "≤ 1.4x"},
              {"goodmorning": {"en": "Hips shoot up first. Lead with the chest and drive the back into the bar.",
                               "uk": "Таз вистрілює першим. Ведіть рух грудьми, тисніть спиною в штангу."}},
              hips_first, unit="x", views=SIDE, fmt="{v:.1f}x",
              norm={"en": "chest and hips rise together", "uk": "груди і таз ідуть разом"},
              tip={"en": "Chest up out of the hole", "uk": "Груди вгору з низу"}),
        Check("lockout", {"en": "Lockout", "uk": "Фіксація вгорі"},
              {"en": "hip {hip:.0f}°, knee {knee:.0f}° at the top", "uk": "таз {hip:.0f}°, коліно {knee:.0f}° вгорі"},
              {"en": "both ≥ 165°", "uk": "обидва ≥ 165°"},
              {"soft": {"en": "Not standing all the way up. Finish each rep with hips and knees locked.",
                        "uk": "Не випрямляєтесь до кінця. Завершуйте з прямими тазом і колінами."}},
              lockout, unit="°", views=SIDE, fmt="{v:.0f}°",
              norm={"en": "hips and knees locked at the top", "uk": "таз і коліна прямі вгорі"}),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "{v:.0f} cm horizontal travel", "uk": "{v:.0f} см горизонтального руху"},
              {"en": "≤ 6 cm", "uk": "≤ 6 см"},
              {"drift": {"en": "Bar wanders forward/back. Aim for a straight vertical line over mid-foot.",
                         "uk": "Штанга гуляє вперед-назад. Тримайте вертикальну лінію над серединою стопи."}},
              bar_path, unit="cm", views=SIDE, fmt="{v:.0f} cm",
              norm={"en": "straight vertical line", "uk": "пряма вертикальна лінія"}),
        Check("knees_track", {"en": "Knees over the feet", "uk": "Коліна над стопами"},
              {"en": "knees {v:+.0f} cm vs feet width", "uk": "коліна {v:+.0f} см відносно ширини стоп"},
              {"en": "≥ -3 cm", "uk": "≥ -3 см"},
              {"cave": {"en": "Knees cave in. Push them out over the toes on the way up.",
                        "uk": "Коліна заходять всередину. Розводьте їх над носками на підйомі."}},
              knees_track, unit="cm", views=FRONT, fmt="{v:+.0f} cm",
              norm={"en": "knees track over the toes", "uk": "коліна над носками"},
              tip={"en": "Knees out over the toes", "uk": "Коліна над носками"}),
        Check("hips_centre", {"en": "Hips on the centre line", "uk": "Таз по центру"},
              {"en": "hips {v:+.1f} cm off the centre of the feet", "uk": "таз {v:+.1f} см від центру стоп"},
              {"en": "≤ 3 cm", "uk": "≤ 3 см"},
              {"shift": {"en": "Hips shift to one side. Weight even on both feet.",
                         "uk": "Таз зміщується вбік. Вага рівно на обох стопах."}},
              hips_centre, unit="cm", views=FRONT, fmt="{v:+.1f} cm",
              norm={"en": "hips over the centre of the feet", "uk": "таз над центром стоп"}),
        Check("bar_level", {"en": "Bar level", "uk": "Штанга рівно"},
              {"en": "shoulder line tilted {v:.1f}° vs standing", "uk": "лінія плечей нахилена на {v:.1f}° від стійки"},
              {"en": "≤ 3°", "uk": "≤ 3°"},
              {"tilt": {"en": "The bar tilts. Even grip and push evenly through both feet.",
                        "uk": "Штанга перекошується. Рівний хват і тиск обома ногами."}},
              bar_level, unit="°", views=FRONT, fmt="{v:.1f}°",
              norm={"en": "bar level all the way", "uk": "штанга рівно весь рух"}),
        lowering_check(1.0, 0.6, "1-2"),
        speed_note(),
    ],
    numbers=[
        Number("t_ecc", {"en": "Descent time", "uk": "Час спуску"}, "s", "{v:.1f}", at="far_in"),
        Number("knee_bottom", {"en": "Knee at the bottom", "uk": "Коліно внизу"}, "°", "{v:.0f}", at="far_in"),
        Number("t_hold", {"en": "Pause at the bottom", "uk": "Пауза внизу"}, "s", "{v:.1f}", at="far_out"),
        Number("t_con", {"en": "Drive time", "uk": "Час підйому"}, "s", "{v:.1f}", at="end"),
        Number("peak_v", {"en": "Peak speed", "uk": "Пікова швидкість"}, "m/s", "{v:.2f}", at="end"),
        Number("mcv", {"en": "Avg speed up", "uk": "Сер. швидкість вгору"}, "m/s", "{v:.2f}", at="end"),
    ],
    live=[
        Live("knee", {"en": "Knee", "uk": "Коліно"}, lambda s: M.knee(s.body), "°", marker="knee", views=SIDE),
        Live("hip", {"en": "Hip", "uk": "Таз"}, lambda s: M.hip(s.body), "°", marker="hip", check="lockout", views=SIDE),
        Live("torso", {"en": "Torso lean", "uk": "Нахил корпусу"}, lambda s: M.torso_lean(s.body), "°",
             marker="torso", check="torso", views=SIDE),
        Live("depth", {"en": "Hip vs knee", "uk": "Таз від коліна"},
             lambda s: s.body.j("knee")[:, 1] - s.body.j("hip")[:, 1], "cm", check="depth", fmt="{v:+.0f}", views=SIDE),
        Live("midfoot", {"en": "Bar vs midfoot", "uk": "Штанга від стопи"},
             lambda s: M.bar_vs_midfoot(s.body, s.bar), "cm", check="over_midfoot", fmt="{v:+.0f}", views=SIDE),
        Live("knees_f", {"en": "Knees vs feet width", "uk": "Коліна від ширини стоп"},
             lambda s: M.knees_vs_feet(s.body), "cm", marker="knee", check="knees_track", fmt="{v:+.0f}", views=FRONT),
        Live("hips_f", {"en": "Hips off the centre line", "uk": "Таз від центру"},
             lambda s: np.abs(M.hips_off_centre(s.body)), "cm", marker="hip", check="hips_centre", fmt="{v:.1f}",
             views=FRONT),
        Live("tilt_f", {"en": "Shoulder tilt vs standing", "uk": "Нахил плечей від стійки"},
             lambda s: np.abs(M.shoulder_tilt(s.body) - s.extra["standing_shoulder_tilt"]), "°", marker="shoulder",
             check="bar_level", fmt="{v:.1f}", views=FRONT),
        Live("height", {"en": "Bar above the floor", "uk": "Штанга над підлогою"}, lambda s: s.signal, "cm"),
    ],
)
