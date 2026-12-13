"""Back squat, filmed from the side."""
from __future__ import annotations

import numpy as np

from ..body import midfoot, signed_lean
from .base import Check, Exercise, Outcome, RepCtx, bar_speed_check, ge, le, tempo_check


def _bar(body):
    return body.j("shoulder").copy()          # bar sits on the upper back, ~ over the shoulder joint


def _signal(body, bar):
    return bar[:, 1] - body.j("ankle")[:, 1]


def depth(c: RepCtx) -> Outcome:
    f = c.rep.far
    d = float(c.j("knee")[f, 1] - c.j("hip")[f, 1])       # + = hip below knee
    st = ge(d, 0.0, -6.0)
    return Outcome(st, d, {}, None if st == "ok" else "shallow")


def over_midfoot(c: RepCtx) -> Outcome:
    if not c.visible("ankle") or not c.visible("heel"):
        return Outcome("na")
    mf, _ = midfoot(c.body)
    dx = (c.bar[c.whole, 0] - mf[c.whole, 0]) * c.body.facing
    k = int(np.argmax(np.abs(dx)))
    d = float(dx[k])
    st = le(abs(d), 6.0, 10.0)
    return Outcome(st, d, {}, None if st == "ok" else ("front" if d > 0 else "behind"))


def torso(c: RepCtx) -> Outcome:
    lean = float(signed_lean(c.j("shoulder")[c.rep.far], c.j("hip")[c.rep.far], c.body.facing))
    st = le(lean, 45.0, 55.0)
    return Outcome("ok" if st == "ok" else "warn", lean, {}, None if st == "ok" else "lean")


def heels(c: RepCtx) -> Outcome:
    if not c.visible("heel", sl=c.whole):
        return Outcome("na")
    hy = c.j("heel")[:, 1]
    if c.visible("foot_index", sl=c.whole):
        hy = hy - c.j("foot_index")[:, 1]     # heel relative to the toes: cancels whole-foot tracking jitter
    base = float(np.median(hy[c.win(c.rep.start - c.frames(0.3), c.rep.start + 1)]))
    lift = float(np.max(hy[c.whole]) - base)
    st = le(lift, 2.5, 4.5)
    return Outcome(st, lift, {}, None if st == "ok" else "lift")


def hips_first(c: RepCtx) -> Outcome:
    s = c.con
    n = max(2, int(0.4 * (s.stop - s.start)))
    a, b = s.start, s.start + n
    hip_rise = float(c.j("hip")[b, 1] - c.j("hip")[a, 1])
    sh_rise = float(c.j("shoulder")[b, 1] - c.j("shoulder")[a, 1])
    ratio = hip_rise / max(sh_rise, 0.5)
    st = le(ratio, 1.4, 1.8)
    return Outcome(st, ratio, {}, None if st == "ok" else "goodmorning")


def lockout(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    hip = float(np.max(c.joint_angle("shoulder", "hip", "knee")[w]))
    knee = float(np.max(c.joint_angle("hip", "knee", "ankle")[w]))
    v = min(hip, knee)
    st = ge(v, 165, 155)
    return Outcome(st, v, {"hip": hip, "knee": knee}, None if st == "ok" else "soft")


def bar_path(c: RepCtx) -> Outcome:
    x = c.bar[c.whole, 0]
    rng = float(np.max(x) - np.min(x))
    st = le(rng, 6.0, 10.0)
    return Outcome(st, rng, {}, None if st == "ok" else "drift")


SQUAT = Exercise(
    key="squat", name={"en": "Back squat", "uk": "Присідання зі штангою"},
    view="side", rest="high", concentric="back", lockout_at="rest",
    phases={"away": {"en": "DESCENT", "uk": "СПУСК"}, "hold": {"en": "BOTTOM", "uk": "НИЗ"},
            "back": {"en": "ASCENT", "uk": "ПІДЙОМ"}, "rest": {"en": "STAND", "uk": "СТОЙКА"}},
    bar_point=_bar, rep_signal=_signal, min_rom_cm=12.0,
    setup_tip={"en": "Camera side-on at hip height, 3-4 m away, feet visible.",
               "uk": "Камера збоку на рівні таза, 3-4 м, ступні в кадрі."},
    checks=[
        Check("depth", {"en": "Depth", "uk": "Глибина"},
              {"en": "hip {v:+.0f} cm vs knee at bottom (+ = below)", "uk": "таз {v:+.0f} см відносно коліна внизу (+ = нижче)"},
              {"en": "hip at/below knee", "uk": "таз на рівні коліна або нижче"},
              {"shallow": {"en": "Squat is above parallel. Sit down until the hip crease is below the top of the knee.",
                           "uk": "Присід вище паралелі. Опускайтесь, поки згин стегна не буде нижче верху коліна."}},
              depth, unit="cm"),
        Check("over_midfoot", {"en": "Bar over mid-foot", "uk": "Штанга над серединою стопи"},
              {"en": "max {v:+.0f} cm from mid-foot", "uk": "макс. {v:+.0f} см від середини стопи"},
              {"en": "±6 cm", "uk": "±6 см"},
              {"front": {"en": "Bar drifts toward the toes. Keep weight over mid-foot, chest up out of the hole.",
                         "uk": "Штанга зміщується до носків. Тримайте вагу на середині стопи, груди вгору."},
               "behind": {"en": "Bar drifts behind mid-foot. Sit down between the heels, not back.",
                          "uk": "Штанга позаду середини стопи. Сідайте вниз між п'ят, а не назад."}},
              over_midfoot, unit="cm"),
        Check("torso", {"en": "Torso angle", "uk": "Нахил корпусу"},
              {"en": "torso {v:.0f}° from vertical at bottom", "uk": "корпус {v:.0f}° від вертикалі внизу"},
              {"en": "≤ 45° (high-bar)", "uk": "≤ 45° (high-bar)"},
              {"lean": {"en": "Strong forward lean. Fine for low-bar; otherwise brace harder and keep the chest up.",
                        "uk": "Сильний нахил уперед. Нормально для low-bar; інакше сильніше тримайте корпус і груди вгору."}},
              torso, unit="°"),
        Check("heels", {"en": "Heels down", "uk": "П'яти на підлозі"},
              {"en": "heel rose {v:.1f} cm", "uk": "п'ята піднялась на {v:.1f} см"},
              {"en": "≤ 2.5 cm", "uk": "≤ 2.5 см"},
              {"lift": {"en": "Heels come up. Push through the whole foot; consider lifting shoes or ankle mobility work.",
                        "uk": "П'яти відриваються. Тисніть всією стопою; спробуйте штангетки або роботу над гомілкостопом."}},
              heels, unit="cm"),
        Check("hips_first", {"en": "Hips vs chest out of the hole", "uk": "Таз і груди на підйомі"},
              {"en": "hips rose {v:.1f}x faster than shoulders", "uk": "таз піднімався в {v:.1f} раза швидше за плечі"},
              {"en": "≤ 1.4x", "uk": "≤ 1.4x"},
              {"goodmorning": {"en": "Hips shoot up first (good-morning squat). Lead with the chest and drive the back into the bar.",
                               "uk": "Таз вистрілює першим (присід-нахил). Ведіть рух грудьми, тисніть спиною в штангу."}},
              hips_first, unit="x"),
        Check("lockout", {"en": "Lockout", "uk": "Фіксація вгорі"},
              {"en": "hip {hip:.0f}°, knee {knee:.0f}° at top", "uk": "таз {hip:.0f}°, коліно {knee:.0f}° вгорі"},
              {"en": "both ≥ 165°", "uk": "обидва ≥ 165°"},
              {"soft": {"en": "Not standing all the way up. Finish each rep with hips and knees locked.",
                        "uk": "Не випрямляєтесь до кінця. Завершуйте кожне повторення з прямими тазом і колінами."}},
              lockout, unit="°"),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "{v:.0f} cm horizontal travel", "uk": "{v:.0f} см горизонтального руху"},
              {"en": "≤ 6 cm", "uk": "≤ 6 см"},
              {"drift": {"en": "Bar wanders forward/back. Aim for a straight vertical line over mid-foot.",
                         "uk": "Штанга гуляє вперед-назад. Тримайте вертикальну лінію над серединою стопи."}},
              bar_path, unit="cm"),
        tempo_check(1.0, 0.6),
        bar_speed_check(),
    ],
)
