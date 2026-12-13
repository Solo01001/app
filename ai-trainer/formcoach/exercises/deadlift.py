"""Conventional deadlift, filmed from the side."""
from __future__ import annotations

import numpy as np

from ..body import midfoot, signed_lean
from .base import Check, Exercise, Outcome, RepCtx, bar_speed_check, ge, hand_point, le, tempo_check


def _signal(body, bar):
    return bar[:, 1] - body.j("ankle")[:, 1]


def over_midfoot(c: RepCtx) -> Outcome:
    if not c.visible("ankle") or not c.visible("heel"):
        return Outcome("na")
    mf, _ = midfoot(c.body)
    f = c.rep.start
    d = float((c.bar[f, 0] - mf[f, 0]) * c.body.facing)
    st = le(abs(d), 6.0, 12.0)     # hand landmarks are noisy next to the plates: wider band
    return Outcome(st, d, {}, None if st == "ok" else ("front" if d > 0 else "behind"))


def shoulders(c: RepCtx) -> Outcome:
    f = c.rep.start
    d = float((c.j("shoulder")[f, 0] - c.bar[f, 0]) * c.body.facing)   # + = shoulders ahead of the bar
    if d < -3:
        return Outcome("warn", d, {}, "behind")
    if d > 12:
        return Outcome("warn", d, {}, "ahead")
    return Outcome("ok", d)


def hips_first(c: RepCtx) -> Outcome:
    s = c.con
    n = max(2, int(0.35 * (s.stop - s.start)))
    a, b = s.start, s.start + n
    hip_rise = float(c.j("hip")[b, 1] - c.j("hip")[a, 1])
    sh_rise = float(c.j("shoulder")[b, 1] - c.j("shoulder")[a, 1])
    ratio = hip_rise / max(sh_rise, 0.5)
    st = le(ratio, 1.4, 1.8)
    return Outcome(st, ratio, {}, None if st == "ok" else "hips")


def arms(c: RepCtx) -> Outcome:
    a = float(np.min(c.joint_angle("shoulder", "elbow", "wrist")[c.con]))
    st = ge(a, 160, 150)
    return Outcome(st, a, {}, None if st == "ok" else "bent")


def lockout(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    hip = float(np.max(c.joint_angle("shoulder", "hip", "knee")[w]))
    knee = float(np.max(c.joint_angle("hip", "knee", "ankle")[w]))
    v = min(hip, knee)
    st = ge(v, 168, 158)
    return Outcome(st, v, {"hip": hip, "knee": knee}, None if st == "ok" else "soft")


def layback(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    lean = signed_lean(c.j("shoulder")[w], c.j("hip")[w], c.body.facing)
    back = float(-np.min(lean))
    st = le(back, 12.0, 20.0)      # MediaPipe puts the hip point slightly forward: ~5-8° reads as "back" when upright
    return Outcome(st, back, {}, None if st == "ok" else "hyper")


def bar_path(c: RepCtx) -> Outcome:
    x = c.bar[c.con, 0]
    rng = float(np.max(x) - np.min(x))
    st = le(rng, 5.0, 10.0)
    return Outcome(st, rng, {}, None if st == "ok" else "away")


DEADLIFT = Exercise(
    key="deadlift", name={"en": "Deadlift", "uk": "Станова тяга"},
    view="side", rest="low", concentric="away", lockout_at="far",
    phases={"away": {"en": "PULL", "uk": "ТЯГА"}, "hold": {"en": "LOCKOUT", "uk": "ФІКСАЦІЯ"},
            "back": {"en": "LOWER", "uk": "ОПУСКАННЯ"}, "rest": {"en": "FLOOR", "uk": "ПІДЛОГА"}},
    bar_point=lambda b: hand_point(b), rep_signal=_signal, min_rom_cm=15.0,
    setup_tip={"en": "Camera side-on at knee/hip height, whole body and plates in frame.",
               "uk": "Камера збоку на рівні колін/таза, у кадрі все тіло і млинці."},
    checks=[
        Check("over_midfoot", {"en": "Bar over mid-foot (start)", "uk": "Штанга над серединою стопи (старт)"},
              {"en": "{v:+.0f} cm from mid-foot", "uk": "{v:+.0f} см від середини стопи"},
              {"en": "±6 cm", "uk": "±6 см"},
              {"front": {"en": "Bar starts too far out. Step in so the bar is over the middle of your foot.",
                         "uk": "Штанга на старті задалеко. Підійдіть, щоб гриф був над серединою стопи."},
               "behind": {"en": "Bar starts too close (over the toes' base / shins). Set it over mid-foot.",
                          "uk": "Штанга на старті надто близько. Ставте гриф над серединою стопи."}},
              over_midfoot, unit="cm"),
        Check("shoulders", {"en": "Shoulders vs bar (start)", "uk": "Плечі відносно грифа (старт)"},
              {"en": "shoulders {v:+.0f} cm ahead of bar", "uk": "плечі {v:+.0f} см попереду грифа"},
              {"en": "0-12 cm ahead", "uk": "0-12 см попереду"},
              {"behind": {"en": "Shoulders behind the bar: hips too low (squatting the pull). Raise hips until shoulders are just in front.",
                          "uk": "Плечі позаду грифа: таз занизько. Підніміть таз, щоб плечі були трохи попереду."},
               "ahead": {"en": "Shoulders far ahead of the bar. Bring hips down a bit and pull the bar into the shins.",
                         "uk": "Плечі сильно попереду грифа. Трохи опустіть таз і притягніть гриф до гомілок."}},
              shoulders, unit="cm"),
        Check("hips_first", {"en": "Hips rising first", "uk": "Таз іде першим"},
              {"en": "hips rose {v:.1f}x faster than shoulders", "uk": "таз піднімався в {v:.1f} раза швидше за плечі"},
              {"en": "≤ 1.4x", "uk": "≤ 1.4x"},
              {"hips": {"en": "Hips shoot up off the floor. Push the floor away with the legs, keep chest and hips rising together.",
                        "uk": "Таз вистрілює з підлоги. Відштовхуйте підлогу ногами, груди і таз ідуть разом."}},
              hips_first, unit="x"),
        Check("arms", {"en": "Straight arms", "uk": "Прямі руки"},
              {"en": "min elbow {v:.0f}° during the pull", "uk": "мін. лікоть {v:.0f}° під час тяги"},
              {"en": "≥ 160°", "uk": "≥ 160°"},
              {"bent": {"en": "Elbows bend during the pull. Arms are hooks: keep them long and pull the slack out first.",
                        "uk": "Лікті згинаються під час тяги. Руки — гаки: тримайте прямими, спершу вибирайте слабину."}},
              arms, unit="°"),
        Check("lockout", {"en": "Lockout", "uk": "Фіксація"},
              {"en": "hip {hip:.0f}°, knee {knee:.0f}° at top", "uk": "таз {hip:.0f}°, коліно {knee:.0f}° вгорі"},
              {"en": "both ≥ 168°", "uk": "обидва ≥ 168°"},
              {"soft": {"en": "Incomplete lockout. Finish with glutes: stand tall, hips through.",
                        "uk": "Неповна фіксація. Дотискайте сідницями: станьте рівно, таз уперед."}},
              lockout, unit="°"),
        Check("layback", {"en": "No hyperextension", "uk": "Без переразгинання"},
              {"en": "leaned back {v:.0f}° at lockout", "uk": "відхилення назад {v:.0f}° вгорі"},
              {"en": "≤ 12°", "uk": "≤ 12°"},
              {"hyper": {"en": "Leaning back at the top. Stand straight: ribs down, glutes squeezed.",
                         "uk": "Відхиляєтесь назад вгорі. Станьте рівно: ребра вниз, сідниці напружені."}},
              layback, unit="°"),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "{v:.0f} cm horizontal travel", "uk": "{v:.0f} см горизонтального руху"},
              {"en": "≤ 5 cm", "uk": "≤ 5 см"},
              {"away": {"en": "Bar drifts away from the legs. Drag it up the shins and thighs.",
                        "uk": "Гриф відходить від ніг. Ведіть його по гомілках і стегнах."}},
              bar_path, unit="cm"),
        tempo_check(0.8, 0.4),
        bar_speed_check(),
    ],
)
