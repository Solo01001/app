"""Standing overhead press (strict press / push press), filmed from the side.

This is the lift in the original demo: 640x480, side view, 3 reps. The checks
mirror what that analysis reported: knee bend before the press (strict press
keeps the knees above 170°, otherwise it is classified as a push press, not an
error), elbow lockout, torso tipping in the dip, bar over mid-foot, lowering
time (1.5-2 s target).
"""
from __future__ import annotations

import numpy as np

from ..body import angle_from_vertical, midfoot, signed_lean
from .base import Check, Exercise, Outcome, RepCtx, bar_speed_check, ge, hand_point, le, tempo_check


def _signal(body, bar):
    return bar[:, 1] - body.j("shoulder")[:, 1]


def _lockout_frame(c: RepCtx) -> int:
    w = c.lockout_window()
    return w.start + int(np.argmax(c.bar[w, 1]))


def _knee(c: RepCtx) -> np.ndarray:
    return c.joint_angle("hip", "knee", "ankle")


def leg_drive(c: RepCtx) -> Outcome:
    if not c.visible("knee") or not c.visible("ankle"):
        return Outcome("na")
    w = c.win(c.rep.start - c.frames(0.6), c.rep.far_in + 1)
    k = float(np.min(_knee(c)[w]))
    if k >= 170:
        return Outcome("ok", k, {"kind": "strict"})
    return Outcome("info", k, {}, "push")


def lockout(c: RepCtx) -> Outcome:
    a = float(np.max(c.joint_angle("shoulder", "elbow", "wrist")[c.lockout_window()]))
    st = ge(a, 170, 160)
    return Outcome(st, a, {}, None if st == "ok" else "soft")


def over_midfoot(c: RepCtx) -> Outcome:
    if not c.visible("ankle") or not c.visible("heel"):
        return Outcome("na")
    mf, estimated = midfoot(c.body)
    f = _lockout_frame(c)
    dx = float((c.bar[f, 0] - mf[f, 0]) * c.body.facing)       # + = bar in front of mid-foot
    st = le(abs(dx), 5.0, 10.0)
    return Outcome(st, dx, {"est": " (mid-foot estimated from ankle+heel)" if estimated else ""},
                   None if st == "ok" else ("front" if dx > 0 else "behind"))


def bar_path(c: RepCtx) -> Outcome:
    x = c.bar[c.con, 0]
    rng = float(np.max(x) - np.min(x))
    st = le(rng, 6.0, 10.0)
    return Outcome(st, rng, {}, None if st == "ok" else "loop")


def torso(c: RepCtx) -> Outcome:
    lean = signed_lean(c.j("shoulder"), c.j("hip"), c.body.facing)
    base = float(np.median(lean[c.win(c.rep.start - c.frames(0.5), c.rep.start + 1)]))
    w = c.win(c.rep.start - c.frames(0.5), c.rep.end + 1)
    dev = lean[w] - base
    k = int(np.argmax(np.abs(dev)))
    d = float(dev[k])
    st = le(abs(d), 5.0, 10.0)
    return Outcome(st, abs(d), {"dir": "back" if d < 0 else "forward"},
                   None if st == "ok" else ("layback" if d < 0 else "forward"))


def knees_locked(c: RepCtx) -> Outcome:
    if not c.visible("knee") or not c.visible("ankle"):
        return Outcome("na")
    f = _lockout_frame(c)
    k = float(_knee(c)[f])
    st = ge(k, 170, 160)
    return Outcome(st, k, {}, None if st == "ok" else "soft")


def rack_forearm(c: RepCtx) -> Outcome:
    f = c.rep.start
    a = float(angle_from_vertical(c.j("wrist")[f], c.j("elbow")[f]))
    st = le(a, 15.0, 25.0)
    return Outcome(st, a, {}, None if st == "ok" else "stack")


OHP = Exercise(
    key="ohp", name={"en": "Overhead press", "uk": "Жим стоячи"},
    view="side", rest="low", concentric="away", lockout_at="far",
    phases={"away": {"en": "PRESS", "uk": "ЖИМ"}, "hold": {"en": "LOCKOUT", "uk": "ФІКСАЦІЯ"},
            "back": {"en": "LOWER", "uk": "ОПУСКАННЯ"}, "rest": {"en": "RACK", "uk": "СТАРТ"}},
    bar_point=lambda b: hand_point(b), rep_signal=_signal,
    setup_tip={"en": "Camera exactly side-on at chest height; feet, bar and lockout must stay in frame.",
               "uk": "Камера строго збоку на рівні грудей; ступні, штанга і верхня точка мають бути в кадрі."},
    checks=[
        Check("leg_drive", {"en": "Leg drive", "uk": "Робота ніг"},
              {"en": "knee {v:.0f}° before the press", "uk": "коліно {v:.0f}° перед жимом"},
              {"en": "strict: knee ≥ 170°", "uk": "строгий жим: коліно ≥ 170°"},
              {"push": {"en": "Knees dip before the press: this is a push press variant, not an error. For a strict press keep knees locked.",
                        "uk": "Коліна підсідають перед жимом: це варіант швунгу (push press), не помилка. Для строгого жиму тримайте коліна прямими."}},
              leg_drive, unit="°"),
        Check("lockout", {"en": "Lockout", "uk": "Випрямлення ліктів"},
              {"en": "elbow {v:.0f}° at top", "uk": "лікоть {v:.0f}° вгорі"},
              {"en": "≥ 170°", "uk": "≥ 170°"},
              {"soft": {"en": "Elbows stop short of full lockout. Finish the press: biceps by the ears, elbows straight.",
                        "uk": "Лікті не випрямляються до кінця. Дотискайте: біцепси біля вух, лікті прямі."}},
              lockout, unit="°"),
        Check("over_midfoot", {"en": "Bar over mid-foot", "uk": "Штанга над серединою стопи"},
              {"en": "{v:+.0f} cm from mid-foot at lockout{est}", "uk": "{v:+.0f} см від середини стопи вгорі"},
              {"en": "±5 cm", "uk": "±5 см"},
              {"front": {"en": "Bar finishes in front of the mid-foot. Push your head through once the bar passes your forehead.",
                         "uk": "Вгорі штанга попереду середини стопи. Коли штанга проходить лоб, подайте голову вперед під неї."},
               "behind": {"en": "Bar finishes behind the mid-foot: too much layback. Squeeze glutes and stack the bar over the feet.",
                          "uk": "Вгорі штанга позаду середини стопи: надмірний прогин. Напружте сідниці і ведіть штангу над стопами."}},
              over_midfoot, unit="cm"),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "{v:.0f} cm sideways travel while pressing", "uk": "{v:.0f} см горизонтального руху під час жиму"},
              {"en": "≤ 6 cm", "uk": "≤ 6 см"},
              {"loop": {"en": "Bar loops around the face. Tuck the chin and press in a straight vertical line.",
                        "uk": "Штанга обходить обличчя по дузі. Приберіть підборіддя і тисніть по вертикалі."}},
              bar_path, unit="cm"),
        Check("torso", {"en": "Torso", "uk": "Корпус"},
              {"en": "torso tipped {v:.0f}° {dir}", "uk": "корпус відхилився на {v:.0f}°"},
              {"en": "≤ 5° change", "uk": "≤ 5° відхилення"},
              {"layback": {"en": "Leaning back during the press. Brace abs and glutes, ribs down.",
                           "uk": "Відхиляєтесь назад під час жиму. Напружте прес і сідниці, ребра вниз."},
               "forward": {"en": "Torso tips forward in the dip. Keep the dip straight down, chest up.",
                           "uk": "Корпус нахиляється вперед у підсіді. Підсідайте строго вниз, груди вгору."}},
              torso, unit="°"),
        Check("knees_locked", {"en": "Knees at lockout", "uk": "Коліна вгорі"},
              {"en": "knee {v:.0f}° at lockout", "uk": "коліно {v:.0f}° вгорі"},
              {"en": "≥ 170°", "uk": "≥ 170°"},
              {"soft": {"en": "Knees stay bent at the top. Finish standing tall with legs locked.",
                        "uk": "Коліна зігнуті вгорі. Завершуйте рух з прямими ногами."}},
              knees_locked, unit="°"),
        Check("rack_forearm", {"en": "Rack position", "uk": "Стартова позиція"},
              {"en": "forearm {v:.0f}° off vertical", "uk": "передпліччя {v:.0f}° від вертикалі"},
              {"en": "≤ 15°", "uk": "≤ 15°"},
              {"stack": {"en": "Forearms not vertical in the rack. Elbows slightly in front of the bar, wrists stacked.",
                         "uk": "Передпліччя не вертикальні на старті. Лікті трохи попереду штанги, зап'ястя над ліктями."}},
              rack_forearm, unit="°"),
        tempo_check(1.5, 1.0, {"en": "1.5-2 s", "uk": "1.5-2 с"}),
        bar_speed_check(),
    ],
)
