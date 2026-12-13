"""Barbell bench press, filmed from the side (camera at bench height)."""
from __future__ import annotations

import numpy as np

from .. import measures as M
from ..body import angle_from_vertical
from .base import (Check, Exercise, Live, Number, Outcome, RepCtx, SetCtx, hand_point, lowering_check,
                   outcome_ge, outcome_le, speed_note)


def _signal(body, bar):
    return bar[:, 1] - body.j("shoulder")[:, 1]          # bar height above the shoulder joint


def _head_dir(body) -> float:
    """+1 if the head is toward +x in the frame (lifter lying on the bench)."""
    return 1.0 if np.median(body.j("shoulder")[:, 0] - body.j("hip")[:, 0]) >= 0 else -1.0


def prepare(s: SetCtx) -> None:
    for r, m in zip(s.reps, s.metrics):
        m["elbow_bottom"] = round(float(M.elbow(s.body)[r.far]), 0)


def touch_point(c: RepCtx) -> Outcome:
    f = c.rep.far
    sh, hp, bar = c.j("shoulder")[f], c.j("hip")[f], c.bar[f]
    axis = hp - sh
    Lt = np.linalg.norm(axis)
    frac = float(np.dot(bar - sh, axis) / max(Lt * Lt, 1e-9))
    cm = frac * Lt
    if frac < 0.10:
        return Outcome("fail", cm, {"frac": frac * 100}, "high", 45.0)
    if frac < 0.15:
        return Outcome("warn", cm, {"frac": frac * 100}, "high", 85.0)
    if frac > 0.55:
        return Outcome("fail", cm, {"frac": frac * 100}, "low", 45.0)
    if frac > 0.45:
        return Outcome("warn", cm, {"frac": frac * 100}, "low", 85.0)
    return Outcome("ok", cm, {"frac": frac * 100})


def depth(c: RepCtx) -> Outcome:
    f = c.rep.far
    dy = float(c.j("elbow")[f, 1] - c.j("shoulder")[f, 1])    # + = elbow above shoulder level
    return outcome_le(dy, 2.0, 8.0, "partial")


def lockout(c: RepCtx) -> Outcome:
    a = float(np.max(M.elbow(c.body)[c.lockout_window()]))
    return outcome_ge(a, 165.0, 155.0, "soft")          # 2-D pose under-reads full extension by a few degrees


def _lockout_frame(c: RepCtx) -> int:
    w = c.lockout_window()
    return w.start + int(np.argmax(M.elbow(c.body)[w]))


def finish(c: RepCtx) -> Outcome:
    f = _lockout_frame(c)
    dx = float((c.bar[f, 0] - c.j("shoulder")[f, 0]) * _head_dir(c.body))   # + = toward the head
    o = outcome_le(abs(dx), 5.0, 10.0, "feet" if dx < 0 else "face")
    o.value = dx
    return o


def forearms(c: RepCtx) -> Outcome:
    f = c.rep.far
    ang = float(angle_from_vertical(c.j("wrist")[f], c.j("elbow")[f]))
    toward_head = (c.j("wrist")[f, 0] - c.j("elbow")[f, 0]) * _head_dir(c.body) > 0
    return outcome_le(ang, 12.0, 20.0, "tucked" if toward_head else "flared")


def bar_path(c: RepCtx) -> Outcome:
    f, top = c.rep.far, _lockout_frame(c)
    dx = float((c.bar[top, 0] - c.bar[f, 0]) * _head_dir(c.body))      # + = moved back toward the shoulders
    if dx >= 2.0:
        return Outcome("ok", dx)
    if dx >= -2.0:
        return Outcome("warn", dx, {}, "straight", 85.0)
    return Outcome("fail", dx, {}, "forward", 50.0)


def hips(c: RepCtx) -> Outcome:
    hy = c.j("hip")[:, 1]
    base = float(np.median(hy[c.win(c.rep.start - c.frames(0.3), c.rep.start + 1)]))
    return outcome_le(float(np.max(hy[c.con]) - base), 3.0, 6.0, "lift")


BENCH = Exercise(
    key="bench", name={"en": "Bench press", "uk": "Жим лежачи"},
    view="side", rest="high", concentric="back", lockout_at="rest",
    tabs=[(("away",), {"en": "lower", "uk": "опускання"}), (("hold",), {"en": "touch", "uk": "торкання"}),
          (("back",), {"en": "press", "uk": "жим"}), (("rest", "pre"), {"en": "lockout", "uk": "фіксація"})],
    bar_point=lambda b: hand_point(b), rep_signal=_signal, prepare=prepare,
    chart={"en": "Bar height vs shoulder", "uk": "Висота штанги відносно плеча"},
    description={"en": "Works the chest, front delts and triceps; the upper back and legs keep the body tight on the bench.",
                 "uk": "Працюють груди, передні дельти і трицепс; верх спини й ноги тримають тіло щільно на лаві."},
    setup_tip={"en": "Camera at bench height, exactly side-on, whole body and bar in frame.",
               "uk": "Камера на висоті лави, строго збоку, у кадрі все тіло і штанга."},
    checks=[
        Check("touch_point", {"en": "Touch point", "uk": "Точка торкання"},
              {"en": "{v:.0f} cm below the shoulder line ({frac:.0f}% of torso)",
               "uk": "{v:.0f} см нижче лінії плечей ({frac:.0f}% торсу)"},
              {"en": "lower chest, 15-45% of shoulder→hip", "uk": "низ грудей, 15-45% від плеча до таза"},
              {"high": {"en": "Bar touches too high (toward the neck). Bring it down to the lower chest / sternum.",
                        "uk": "Штанга торкається зависоко (ближче до шиї). Опускайте на низ грудей / грудину."},
               "low": {"en": "Bar touches too low (toward the belly). Touch the lower chest, just below the nipples.",
                       "uk": "Штанга торкається занизько (ближче до живота). Торкайтесь низу грудей, трохи нижче сосків."}},
              touch_point, unit="cm", at="far_out", fmt="{v:.0f} cm",
              norm={"en": "lower chest / sternum", "uk": "низ грудей / грудина"},
              tip={"en": "Touch the lower chest", "uk": "Торкайтесь низу грудей"}),
        Check("depth", {"en": "Depth", "uk": "Глибина"},
              {"en": "elbow {v:+.0f} cm vs shoulder at the bottom", "uk": "лікоть {v:+.0f} см відносно плеча внизу"},
              {"en": "elbow at/below shoulder level", "uk": "лікоть на рівні плеча або нижче"},
              {"partial": {"en": "Partial rep: bring the bar all the way to the chest.",
                           "uk": "Неповна амплітуда: опускайте штангу до самих грудей."}},
              depth, unit="cm", at="far_out", fmt="{v:+.0f} cm",
              norm={"en": "bar to the chest, full range", "uk": "штанга до грудей, повна амплітуда"},
              tip={"en": "Touch the chest every rep", "uk": "Торкайтесь грудей щоразу"}),
        Check("lockout", {"en": "Lockout", "uk": "Випрямлення ліктів"},
              {"en": "elbow {v:.0f}° at the top", "uk": "лікоть {v:.0f}° вгорі"},
              {"en": "≥ 165°", "uk": "≥ 165°"},
              {"soft": {"en": "Finish every rep: straighten the elbows fully at the top.",
                        "uk": "Завершуйте кожне повторення: повністю випрямляйте лікті вгорі."}},
              lockout, unit="°", fmt="{v:.0f}°",
              norm={"en": "elbows straight at the top", "uk": "лікті прямі вгорі"},
              tip={"en": "Lock the elbows out", "uk": "Випрямляйте лікті"}),
        Check("finish", {"en": "Finish position", "uk": "Позиція вгорі"},
              {"en": "bar {v:+.0f} cm from the shoulder joint (+ = toward head)",
               "uk": "штанга {v:+.0f} см від плечового суглоба (+ = до голови)"},
              {"en": "over the shoulders (±5 cm)", "uk": "над плечима (±5 см)"},
              {"feet": {"en": "Lockout is too far toward the feet. Finish with the bar stacked over the shoulder joint.",
                        "uk": "Вгорі штанга задалеко в бік ніг. Завершуйте жим над плечовим суглобом."},
               "face": {"en": "Lockout drifts over the face. Finish over the shoulder joint.",
                        "uk": "Вгорі штанга заходить за обличчя. Завершуйте над плечовим суглобом."}},
              finish, unit="cm", fmt="{v:+.0f} cm",
              norm={"en": "bar stacked over the shoulders", "uk": "штанга над плечима"},
              tip={"en": "Finish over the shoulders", "uk": "Завершуйте над плечима"}),
        Check("forearms", {"en": "Elbows / forearms", "uk": "Лікті / передпліччя"},
              {"en": "forearm {v:.0f}° off vertical at the bottom", "uk": "передпліччя {v:.0f}° від вертикалі внизу"},
              {"en": "≤ 12°", "uk": "≤ 12°"},
              {"tucked": {"en": "Elbows too tucked for this touch point. Let them come up so wrists stay over elbows.",
                          "uk": "Лікті надто притиснуті для цієї точки торкання. Трохи розведіть, щоб зап'ястя були над ліктями."},
               "flared": {"en": "Elbows sit behind the bar. Tuck them to ~45-70° so the forearms stay vertical.",
                          "uk": "Лікті позаду штанги. Притисніть до ~45-70°, щоб передпліччя були вертикальні."}},
              forearms, unit="°", at="far_out", fmt="{v:.0f}°",
              norm={"en": "wrists stacked over the elbows", "uk": "зап'ястя над ліктями"},
              tip={"en": "Wrists over the elbows", "uk": "Зап'ястя над ліктями"}),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "bar moved {v:+.0f} cm toward the shoulders", "uk": "штанга змістилась на {v:+.0f} см до плечей"},
              {"en": "J-curve back to the shoulders", "uk": "J-траєкторія назад до плечей"},
              {"straight": {"en": "Bar goes straight up from the chest. Press slightly back toward the face (J-curve).",
                            "uk": "Штанга йде строго вертикально від грудей. Тисніть трохи назад до обличчя (J-траєкторія)."},
               "forward": {"en": "Bar drifts toward the feet while pressing. Push it back over the shoulders.",
                           "uk": "Під час жиму штанга йде в бік ніг. Ведіть її назад над плечі."}},
              bar_path, unit="cm", fmt="{v:+.0f} cm",
              norm={"en": "J-curve: chest to shoulders", "uk": "J-траєкторія: від грудей до плечей"},
              tip={"en": "Press back toward the face", "uk": "Тисніть назад до обличчя"}),
        Check("hips", {"en": "Hips on the bench", "uk": "Таз на лаві"},
              {"en": "hips rose {v:.1f} cm while pressing", "uk": "таз піднявся на {v:.1f} см під час жиму"},
              {"en": "≤ 3 cm", "uk": "≤ 3 см"},
              {"lift": {"en": "Hips come off the bench. Drive with the legs but keep the glutes down.",
                        "uk": "Таз відривається від лави. Тисніть ногами, але тримайте сідниці на лаві."}},
              hips, unit="cm", fmt="{v:.1f} cm",
              norm={"en": "glutes stay on the bench", "uk": "сідниці на лаві"},
              tip={"en": "Glutes on the bench", "uk": "Сідниці на лаві"}),
        lowering_check(1.0, 0.6, "1-2"),
        speed_note(),
    ],
    numbers=[
        Number("t_ecc", {"en": "Lowering time", "uk": "Час опускання"}, "s", "{v:.1f}", at="far_in"),
        Number("elbow_bottom", {"en": "Elbow at the chest", "uk": "Лікоть внизу"}, "°", "{v:.0f}", at="far_in"),
        Number("t_hold", {"en": "Pause on the chest", "uk": "Пауза на грудях"}, "s", "{v:.1f}", at="far_out"),
        Number("t_con", {"en": "Press time", "uk": "Час жиму"}, "s", "{v:.1f}", at="end"),
        Number("peak_v", {"en": "Peak speed", "uk": "Пікова швидкість"}, "m/s", "{v:.2f}", at="end"),
        Number("mcv", {"en": "Avg speed up", "uk": "Сер. швидкість вгору"}, "m/s", "{v:.2f}", at="end"),
    ],
    live=[
        Live("elbow", {"en": "Elbow", "uk": "Лікоть"}, lambda s: M.elbow(s.body), "°", marker="elbow", check="lockout"),
        Live("forearm", {"en": "Forearm from vertical", "uk": "Передпліччя від вертикалі"},
             lambda s: angle_from_vertical(s.body.j("wrist"), s.body.j("elbow")), "°", marker="wrist", check="forearms"),
        Live("hip", {"en": "Hip lift", "uk": "Підйом таза"},
             lambda s: s.body.j("hip")[:, 1] - np.median(s.body.j("hip")[:, 1]), "cm", marker="hip", check="hips",
             fmt="{v:+.1f}"),
        Live("bar_sh", {"en": "Bar vs shoulder", "uk": "Штанга від плеча"}, lambda s: s.signal, "cm", fmt="{v:+.0f}"),
    ],
)
