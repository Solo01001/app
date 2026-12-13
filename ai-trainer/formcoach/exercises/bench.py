"""Barbell bench press, filmed from the side (camera at bench height)."""
from __future__ import annotations

import numpy as np

from ..body import angle_from_vertical
from .base import Check, Exercise, Outcome, RepCtx, bar_speed_check, ge, hand_point, le, tempo_check


def _bar(body):
    return hand_point(body)


def _signal(body, bar):
    return bar[:, 1] - body.j("shoulder")[:, 1]          # bar height above the shoulder joint


def _head_dir(c: RepCtx) -> float:
    """+1 if the head is toward +x in the frame (lifter lying on the bench)."""
    d = np.median(c.j("shoulder")[:, 0] - c.j("hip")[:, 0])
    return 1.0 if d >= 0 else -1.0


def _lockout_frame(c: RepCtx) -> int:
    w = c.lockout_window()
    ang = c.joint_angle("shoulder", "elbow", "wrist")[w]
    return w.start + int(np.argmax(ang))


# 1. touch point -------------------------------------------------------------
def touch_point(c: RepCtx) -> Outcome:
    f = c.rep.far
    sh, hp, bar = c.j("shoulder")[f], c.j("hip")[f], c.bar[f]
    axis = hp - sh
    L = np.linalg.norm(axis)
    frac = float(np.dot(bar - sh, axis) / max(L * L, 1e-9))
    cm = frac * L
    if frac < 0.10:
        return Outcome("fail", cm, {"frac": frac * 100}, "high")
    if frac < 0.15:
        return Outcome("warn", cm, {"frac": frac * 100}, "high")
    if frac > 0.55:
        return Outcome("fail", cm, {"frac": frac * 100}, "low")
    if frac > 0.45:
        return Outcome("warn", cm, {"frac": frac * 100}, "low")
    return Outcome("ok", cm, {"frac": frac * 100})


# 2. depth -------------------------------------------------------------------
def depth(c: RepCtx) -> Outcome:
    f = c.rep.far
    dy = float(c.j("elbow")[f, 1] - c.j("shoulder")[f, 1])    # + = elbow above shoulder level
    st = le(dy, 2.0, 8.0)
    return Outcome(st, dy, {}, None if st == "ok" else "partial")


# 3. lockout -----------------------------------------------------------------
def lockout(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    a = float(np.max(c.joint_angle("shoulder", "elbow", "wrist")[w]))
    st = ge(a, 165, 155)          # 2-D pose under-reads full extension by a few degrees
    return Outcome(st, a, {}, None if st == "ok" else "soft")


# 4. finish position ---------------------------------------------------------
def finish_position(c: RepCtx) -> Outcome:
    f = _lockout_frame(c)
    dx = float((c.bar[f, 0] - c.j("shoulder")[f, 0]) * _head_dir(c))   # + = toward the head
    st = le(abs(dx), 5.0, 10.0)
    cue = None if st == "ok" else ("feet" if dx < 0 else "face")
    return Outcome(st, dx, {}, cue)


# 5. elbows / forearms -------------------------------------------------------
def forearms(c: RepCtx) -> Outcome:
    f = c.rep.far
    ang = float(angle_from_vertical(c.j("wrist")[f], c.j("elbow")[f]))
    toward_head = (c.j("wrist")[f, 0] - c.j("elbow")[f, 0]) * _head_dir(c) > 0
    st = le(ang, 12.0, 20.0)
    return Outcome(st, ang, {}, None if st == "ok" else ("tucked" if toward_head else "flared"))


# 6. bar path (J-curve) ------------------------------------------------------
def bar_path(c: RepCtx) -> Outcome:
    f, top = c.rep.far, _lockout_frame(c)
    dx = float((c.bar[top, 0] - c.bar[f, 0]) * _head_dir(c))      # + = moved back toward the shoulders
    if dx >= 2.0:
        return Outcome("ok", dx)
    if dx >= -2.0:
        return Outcome("warn", dx, {}, "straight")
    return Outcome("fail", dx, {}, "forward")


# 7. hips on the bench -------------------------------------------------------
def hips(c: RepCtx) -> Outcome:
    hy = c.j("hip")[:, 1]
    base = float(np.median(hy[c.win(c.rep.start - c.frames(0.3), c.rep.start + 1)]))
    rise = float(np.max(hy[c.con]) - base)
    st = le(rise, 3.0, 6.0)
    return Outcome(st, rise, {}, None if st == "ok" else "lift")


BENCH = Exercise(
    key="bench", name={"en": "Bench press", "uk": "Жим лежачи"},
    view="side", rest="high", concentric="back", lockout_at="rest",
    phases={"away": {"en": "ECCENTRIC", "uk": "ОПУСКАННЯ"}, "hold": {"en": "BOTTOM", "uk": "НИЗ"},
            "back": {"en": "CONCENTRIC", "uk": "ЖИМ"}, "rest": {"en": "TOP", "uk": "ВЕРХ"}},
    bar_point=_bar, rep_signal=_signal,
    setup_tip={"en": "Camera at bench height, exactly side-on, whole body and bar in frame.",
               "uk": "Камера на висоті лави, строго збоку, у кадрі все тіло і штанга."},
    checks=[
        Check("touch_point", {"en": "Touch point", "uk": "Точка торкання"},
              {"en": "{v:.0f} cm below shoulder line ({frac:.0f}% of torso)",
               "uk": "{v:.0f} см нижче лінії плечей ({frac:.0f}% торсу)"},
              {"en": "lower chest, 15-45% of shoulder→hip", "uk": "низ грудей, 15-45% від плеча до таза"},
              {"high": {"en": "Bar touches too high (toward the neck). Bring it down to the lower chest / sternum.",
                        "uk": "Штанга торкається зависоко (ближче до шиї). Опускайте на низ грудей / грудину."},
               "low": {"en": "Bar touches too low (toward the belly). Touch at the lower chest, just below the nipples.",
                       "uk": "Штанга торкається занизько (ближче до живота). Торкайтесь низу грудей, трохи нижче сосків."}},
              touch_point, unit="cm"),
        Check("depth", {"en": "Depth", "uk": "Глибина"},
              {"en": "elbow {v:+.0f} cm vs shoulder at bottom", "uk": "лікоть {v:+.0f} см відносно плеча внизу"},
              {"en": "elbow at/below shoulder level", "uk": "лікоть на рівні плеча або нижче"},
              {"partial": {"en": "Partial rep: bring the bar all the way to the chest.",
                           "uk": "Неповна амплітуда: опускайте штангу до самих грудей."}},
              depth, unit="cm"),
        Check("lockout", {"en": "Lockout", "uk": "Випрямлення ліктів"},
              {"en": "elbow {v:.0f}° at top", "uk": "лікоть {v:.0f}° вгорі"},
              {"en": "≥ 165°", "uk": "≥ 165°"},
              {"soft": {"en": "Finish every rep: straighten the elbows fully at the top.",
                        "uk": "Завершуйте кожне повторення: повністю випрямляйте лікті вгорі."}},
              lockout, unit="°"),
        Check("finish", {"en": "Finish position", "uk": "Позиція вгорі"},
              {"en": "bar {v:+.0f} cm from shoulder joint (+ = toward head)", "uk": "штанга {v:+.0f} см від плечового суглоба (+ = до голови)"},
              {"en": "bar over the shoulders (±5 cm)", "uk": "штанга над плечима (±5 см)"},
              {"feet": {"en": "Lockout is too far toward the feet. Finish with the bar stacked over the shoulder joint.",
                        "uk": "Вгорі штанга задалеко в бік ніг. Завершуйте жим над плечовим суглобом."},
               "face": {"en": "Lockout drifts over the face. Finish over the shoulder joint, not behind it.",
                        "uk": "Вгорі штанга заходить за обличчя. Завершуйте над плечовим суглобом."}},
              finish_position, unit="cm"),
        Check("forearms", {"en": "Elbows / forearms", "uk": "Лікті / передпліччя"},
              {"en": "forearm {v:.0f}° off vertical at bottom", "uk": "передпліччя {v:.0f}° від вертикалі внизу"},
              {"en": "≤ 12° (wrists over elbows)", "uk": "≤ 12° (зап'ястя над ліктями)"},
              {"tucked": {"en": "Elbows too tucked for this touch point. Let them come up a little so wrists stay over elbows.",
                          "uk": "Лікті надто притиснуті для цієї точки торкання. Трохи розведіть, щоб зап'ястя були над ліктями."},
               "flared": {"en": "Elbows flare / sit behind the bar. Tuck them to ~45-70° so the forearms stay vertical.",
                          "uk": "Лікті розведені / позаду штанги. Притисніть до ~45-70°, щоб передпліччя були вертикальні."}},
              forearms, unit="°"),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "bar moved {v:+.0f} cm toward shoulders bottom→top", "uk": "штанга змістилась на {v:+.0f} см до плечей знизу вгору"},
              {"en": "J-curve: back toward the shoulders", "uk": "J-траєкторія: назад до плечей"},
              {"straight": {"en": "Bar goes straight up from the chest. Press slightly back toward the face (J-curve).",
                            "uk": "Штанга йде строго вертикально від грудей. Тисніть трохи назад до обличчя (J-траєкторія)."},
               "forward": {"en": "Bar drifts toward the feet while pressing. Push it back over the shoulders.",
                           "uk": "Під час жиму штанга йде в бік ніг. Ведіть її назад над плечі."}},
              bar_path, unit="cm"),
        Check("hips", {"en": "Hips on bench", "uk": "Таз на лаві"},
              {"en": "hip rose {v:.1f} cm while pressing", "uk": "таз піднявся на {v:.1f} см під час жиму"},
              {"en": "≤ 3 cm", "uk": "≤ 3 см"},
              {"lift": {"en": "Hips come off the bench. Drive with the legs but keep the glutes down.",
                        "uk": "Таз відривається від лави. Тисніть ногами, але тримайте сідниці на лаві."}},
              hips, unit="cm"),
        tempo_check(1.0, 0.6),
        bar_speed_check(),
    ],
)
