"""Standing barbell press, filmed from the side: strict press or push press.

This is the lift of the original demo (side view, 3 reps, 15 s). The app
recognises the variant on its own: if the knees bend before every press, it is
a push press and the dip is judged for quality (depth 120-150°, torso
vertical) instead of being flagged as cheating. Checks, in the original order:

  torso vertical in the dip · dip depth (knee) · elbow lockout · arm vertical at
  the top · bar over mid-foot at the top · low-back arch at the top (from the
  body mask) · lean-back at the top · forearm vertical in the rack · lowering
  time  (+ peak speed as a note)
"""
from __future__ import annotations

import numpy as np

from .. import measures as M
from ..body import midfoot
from .base import (STD_NUMBERS, Check, Exercise, Live, Number, Outcome, RepCtx, SetCtx, hand_point,
                   lowering_check, outcome_ge, outcome_le, speed_note)

SIDE, FRONT = ("side",), ("front",)
STRICT_KNEE = 170.0          # a strict press keeps the knees above this
DIP_RANGE = (120.0, 150.0)   # a good push-press dip


def _signal(body, bar):
    return bar[:, 1] - body.j("shoulder")[:, 1]          # bar height vs the shoulder


def _knee(body):
    return M.knee(body)


def prepare(s: SetCtx) -> None:
    """Find the dip before every press and store per-rep numbers."""
    knee = _knee(s.body)
    lean = M.torso_lean(s.body)
    prev_end = 0
    for r, m in zip(s.reps, s.metrics):
        w0 = max(prev_end, r.start - s.frames(1.5))
        stand = float(np.percentile(knee[w0:r.start + 1], 90)) if r.start > w0 else float(knee[r.start])
        drive = slice(w0, min(r.far_in, r.start + s.frames(0.25)) + 1)
        k_idx = drive.start + int(np.argmin(knee[drive]))
        k_min = float(knee[k_idx])
        if k_min < min(stand - 8.0, STRICT_KNEE):
            # dip starts where the knee first leaves the standing angle
            before = np.flatnonzero(knee[w0:k_idx + 1] >= stand - 3.0)
            r.pre = int(w0 + before[-1]) if len(before) else w0
        m["dip_knee"] = round(k_min, 1)
        m["dip"] = bool(k_min < STRICT_KNEE)
        m["t_dip"] = round((r.start - r.pre) / s.fps, 2)
        base = float(lean[r.pre])
        dip_w = slice(r.pre, min(r.far_in, r.start + s.frames(0.15)) + 1)
        m["dip_torso"] = round(float(np.max(np.abs(lean[dip_w] - base))), 1)
        prev_end = r.end
    # live "Low back vs start": the curve relative to the current rep's start
    lb = s.extra.get("lowback_mm")
    if lb is not None:
        rel = np.full(s.body.n, np.nan)
        for k, r in enumerate(s.reps):
            a = r.pre if k == 0 else s.reps[k - 1].end + 1
            b = s.reps[k + 1].pre if k + 1 < len(s.reps) else s.body.n
            rel[a:b] = lb[a:b] - lb[r.pre]
        if s.reps:
            rel[: s.reps[0].pre] = lb[: s.reps[0].pre] - lb[s.reps[0].pre]
        s.extra["lowback_rel"] = rel


def variant(s: SetCtx) -> dict | None:
    if not s.metrics:
        return None
    dips = [m["dip"] for m in s.metrics]
    if sum(dips) >= max(1, (len(dips) + 1) // 2):
        k = [m["dip_knee"] for m in s.metrics]
        return {"key": "push_press",
                "name": {"en": "Push press", "uk": "Швунг жимовий"},
                "text": {"en": f"Before every press the knees bend to {min(k):.0f}-{max(k):.0f}° and the bar leaves the "
                               "shoulders as the legs straighten. A strict press keeps the knees above 170°. "
                               "The dip is judged for quality instead of being flagged as cheating.",
                         "uk": f"Перед кожним жимом коліна згинаються до {min(k):.0f}-{max(k):.0f}°, і штанга йде з плечей, "
                               "коли ноги випрямляються. Строгий жим тримає коліна вище 170°. "
                               "Підсід оцінюється за якістю, а не позначається як читинг."}}
    return {"key": "strict_press", "name": {"en": "Strict press", "uk": "Жим стоячи (строгий)"},
            "text": {"en": "Knees stay locked: a strict press.", "uk": "Коліна прямі: строгий жим."}}


# ---------------------------------------------------------------- checks

def torso_dip(c: RepCtx) -> Outcome:
    return outcome_le(c.metrics["dip_torso"], 4.4, 9.0, "tip")


def dip_depth(c: RepCtx) -> Outcome:
    k = c.metrics["dip_knee"]
    if k >= STRICT_KNEE:
        return Outcome("ok", k, {}, None, 100.0)                     # strict press, no dip
    if DIP_RANGE[0] <= k <= DIP_RANGE[1]:
        return Outcome("variant", k, {}, "pushpress")
    if k > DIP_RANGE[1]:
        return Outcome("warn", k, {}, "shallow", 85.0)
    return Outcome("warn", k, {}, "deep", 85.0)


def elbow_lockout(c: RepCtx) -> Outcome:
    a = float(np.max(M.elbow(c.body)[c.lockout_window()]))
    return outcome_ge(a, 168.0, 158.0, "soft")


def arm_vertical(c: RepCtx) -> Outcome:
    f = c.lockout_frame()
    a = float(M.arm(c.body)[f])
    o = outcome_le(abs(a), 6.0, 12.0, "front" if a > 0 else "back")
    o.value = a
    return o


def bar_midfoot(c: RepCtx) -> Outcome:
    if not c.visible("ankle") or not c.visible("heel"):
        return Outcome("na")
    f = c.lockout_frame()
    d = float(M.bar_vs_midfoot(c.body, c.bar)[f])
    _, est = midfoot(c.body)
    o = outcome_le(abs(d), 7.0, 12.0, "front" if d > 0 else "behind", {"est": est})
    o.value = d
    return o


def low_back(c: RepCtx) -> Outcome:
    lb = c.s.extra.get("lowback_mm")
    if lb is None:
        return Outcome("na")
    f = c.lockout_frame()
    d = float(lb[f] - lb[c.rep.pre])
    o = outcome_le(d, 10.0, 20.0, "arch")
    o.value = d
    return o


def lean_back(c: RepCtx) -> Outcome:
    f = c.lockout_frame()
    back = float(M.torso_back(c.body)[f])
    o = outcome_le(max(back, 0.0), 6.9, 12.0, "layback")
    o.value = back
    return o


def rack_forearm(c: RepCtx) -> Outcome:
    f = c.rep.pre
    a = float(M.forearm(c.body)[f])
    o = outcome_le(abs(a), 10.0, 18.0, "stack")
    o.value = a
    return o


def bar_level(c: RepCtx) -> Outcome:
    t = M.bar_tilt(c.body, hand_point(c.body, "left"), hand_point(c.body, "right"))[c.con]
    return outcome_le(float(np.max(np.abs(t))), 3.0, 6.0, "tilt")


PRESS = Exercise(
    key="press", name={"en": "Overhead press", "uk": "Жим стоячи"},
    view="side", rest="low", concentric="away", lockout_at="far",
    tabs=[(("pre",), {"en": "dip", "uk": "підсід"}), (("away",), {"en": "press", "uk": "жим"}),
          (("hold",), {"en": "lockout", "uk": "фіксація"}), (("back",), {"en": "lower", "uk": "опускання"})],
    bar_point=lambda b: hand_point(b), rep_signal=_signal,
    chart={"en": "Bar height vs shoulder", "uk": "Висота штанги відносно плеча"},
    description={"en": "Works the front and side delts, triceps, upper traps and serratus, with the legs driving "
                       "and the core holding the torso still.",
                 "uk": "Працюють передні й середні дельти, трицепс, верх трапецій і зубчасті м'язи; ноги дають "
                       "поштовх, а кор тримає корпус нерухомо."},
    setup_tip={"en": "Camera exactly side-on at chest height; feet, bar and lockout must stay in frame.",
               "uk": "Камера строго збоку на рівні грудей; ступні, штанга і верхня точка мають бути в кадрі."},
    prepare=prepare, variant=variant,
    checks=[
        Check("torso_dip", {"en": "Torso vertical in the dip", "uk": "Корпус вертикально в підсіді"},
              {"en": "torso shifted {v:.0f}° in the dip", "uk": "корпус змістився на {v:.0f}° у підсіді"},
              {"en": "< 4.5°", "uk": "< 4,5°"},
              {"tip": {"en": "Torso tips in the dip. Dip straight down: torso upright, knees forward, heels down.",
                       "uk": "Корпус нахиляється в підсіді. Підсідайте строго вниз: корпус рівно, коліна вперед, п'яти на підлозі."}},
              torso_dip, unit="°", at="start", views=SIDE, fmt={"en": "{v:.0f}° shift", "uk": "зсув {v:.0f}°"},
              norm={"en": "dip straight down, torso upright", "uk": "підсід строго вниз, корпус рівно"},
              tip={"en": "Dip straight down, keep the torso upright", "uk": "Підсід строго вниз, корпус рівно"}),
        Check("dip_depth", {"en": "Dip depth, knee", "uk": "Глибина підсіду, коліно"},
              {"en": "knee {v:.0f}° at the bottom of the dip", "uk": "коліно {v:.0f}° внизу підсіду"},
              {"en": "120-150° for a push press", "uk": "120-150° для швунгу"},
              {"pushpress": {"en": "the same push-press dip every rep", "uk": "однаковий підсід швунгу щоразу"},
               "shallow": {"en": "Shallow dip: the legs barely help. Dip to a 120-150° knee for a real drive.",
                           "uk": "Мілкий підсід: ноги майже не допомагають. Підсідайте до 120-150° у коліні."},
               "deep": {"en": "Dip is too deep: you lose the stretch reflex. Keep it a short, fast 120-150° dip.",
                        "uk": "Підсід зависокий за глибиною: губиться пружність. Короткий швидкий підсід до 120-150°."}},
              dip_depth, unit="°", at="start", views=SIDE, fmt="{v:.0f}°",
              norm={"en": "120-150° for a push press (strict: knees > 170°)", "uk": "120-150° для швунгу (строгий: коліна > 170°)"},
              tip={"en": "Dip to a 120-150° knee", "uk": "Підсід до 120-150° у коліні"}),
        Check("elbow_lockout", {"en": "Elbow lockout", "uk": "Випрямлення ліктів"},
              {"en": "elbow {v:.0f}° at the top", "uk": "лікоть {v:.0f}° вгорі"},
              {"en": "≥ 168°", "uk": "≥ 168°"},
              {"soft": {"en": "The elbows stop just short of straight. Press until the biceps reach the ears.",
                        "uk": "Лікті не випрямляються до кінця. Тисніть, поки біцепси не дійдуть до вух."}},
              elbow_lockout, unit="°", at="far_out", fmt="{v:.0f}°",
              norm={"en": "elbows straight, 168° or more", "uk": "лікті прямі, 168° і більше"},
              tip={"en": "Finish the lockout: biceps to the ears", "uk": "Дотисніть: біцепси до вух"}),
        Check("arm_vertical", {"en": "Arm vertical at the top", "uk": "Рука вертикально вгорі"},
              {"en": "arm {v:+.0f}° from vertical at lockout", "uk": "рука {v:+.0f}° від вертикалі вгорі"},
              {"en": "within 6°", "uk": "до 6°"},
              {"front": {"en": "Bar finishes in front of the shoulder. Push the head through so the wrist stacks over the shoulder.",
                         "uk": "Вгорі штанга попереду плеча. Подайте голову вперед, щоб зап'ястя було над плечем."},
               "back": {"en": "Bar finishes behind the shoulder. Stack the wrist right over the shoulder joint.",
                        "uk": "Вгорі штанга позаду плеча. Тримайте зап'ястя рівно над плечовим суглобом."}},
              arm_vertical, unit="°", at="far_out", views=SIDE, fmt="{v:+.0f}°",
              norm={"en": "wrist stacked over the shoulder, vertical path", "uk": "зап'ястя над плечем, вертикальна траєкторія"},
              tip={"en": "Stack the wrist over the shoulder", "uk": "Зап'ястя над плечем"}),
        Check("bar_midfoot", {"en": "Bar over midfoot at the top", "uk": "Штанга над серединою стопи вгорі"},
              {"en": "bar {v:+.0f} cm from mid-foot at lockout", "uk": "штанга {v:+.0f} см від середини стопи вгорі"},
              {"en": "within 7 cm", "uk": "до 7 см"},
              {"front": {"en": "Bar finishes in front of the mid-foot. Bring it back over the middle of the foot.",
                         "uk": "Вгорі штанга попереду середини стопи. Поверніть її над середину стопи."},
               "behind": {"en": "Bar finishes behind the mid-foot: too much lean-back. Stack it over the feet.",
                          "uk": "Вгорі штанга позаду середини стопи: забагато прогину. Ведіть над стопами."}},
              bar_midfoot, unit="cm", at="far_out", views=SIDE, fmt="{v:+.0f} cm",
              norm={"en": "finishes over the middle of the foot", "uk": "завершується над серединою стопи"},
              tip={"en": "Finish over the middle of the foot", "uk": "Завершуйте над серединою стопи"}),
        Check("low_back", {"en": "Low back arch at the top", "uk": "Прогин поперека вгорі"},
              {"en": "low back {v:+.0f} mm vs the start", "uk": "поперек {v:+.0f} мм відносно старту"},
              {"en": "≤ +10 mm extra arch", "uk": "≤ +10 мм додаткового прогину"},
              {"arch": {"en": "The low back arches as the bar goes overhead. Ribs down, squeeze the glutes.",
                        "uk": "Поперек прогинається, коли штанга йде над головою. Ребра вниз, сідниці напружені."}},
              low_back, unit="mm", at="far_out", views=SIDE, fmt="{v:+.0f} mm",
              norm={"en": "neutral spine, ribs down, no extra arch", "uk": "нейтральна спина, ребра вниз, без додаткового прогину"},
              tip={"en": "Ribs down, glutes tight", "uk": "Ребра вниз, сідниці напружені"}),
        Check("lean_back", {"en": "Lean-back at the top", "uk": "Відхилення назад вгорі"},
              {"en": "torso {v:.0f}° back at lockout", "uk": "корпус {v:.0f}° назад вгорі"},
              {"en": "< 7°", "uk": "< 7°"},
              {"layback": {"en": "Leaning back at the top. Brace abs and glutes, stand tall under the bar.",
                           "uk": "Відхиляєтесь назад вгорі. Напружте прес і сідниці, стійте рівно під штангою."}},
              lean_back, unit="°", at="far_out", views=SIDE, fmt="{v:.0f}°",
              norm={"en": "no lean-back, under 7°", "uk": "без відхилення назад, менше 7°"},
              tip={"en": "Stand tall, no lean-back", "uk": "Стійте рівно, без прогину назад"}),
        Check("rack_forearm", {"en": "Forearm vertical in the rack", "uk": "Передпліччя вертикально на старті"},
              {"en": "forearm {v:+.0f}° from vertical in the rack", "uk": "передпліччя {v:+.0f}° від вертикалі на старті"},
              {"en": "within 10°", "uk": "до 10°"},
              {"stack": {"en": "Forearms are not vertical in the rack. Elbows right under the wrists.",
                         "uk": "Передпліччя не вертикальні на старті. Лікті точно під зап'ястями."}},
              rack_forearm, unit="°", at="end", views=SIDE, fmt="{v:+.0f}°",
              norm={"en": "vertical, within 10°", "uk": "вертикально, до 10°"},
              tip={"en": "Elbows under the wrists in the rack", "uk": "Лікті під зап'ястями на старті"}),
        Check("bar_level", {"en": "Bar level", "uk": "Штанга рівно"},
              {"en": "bar tilted up to {v:.1f}° in the press", "uk": "штанга нахилялась до {v:.1f}° у жимі"},
              {"en": "≤ 3°", "uk": "≤ 3°"},
              {"tilt": {"en": "The bar tilts: one arm leads. Press both hands evenly.",
                        "uk": "Штанга перекошується: одна рука випереджає. Тисніть обома руками рівно."}},
              bar_level, unit="°", views=FRONT, at="far_out", fmt="{v:.1f}°",
              norm={"en": "both arms together", "uk": "обидві руки разом"},
              tip={"en": "Press both hands evenly", "uk": "Тисніть рівно обома руками"}),
        lowering_check(1.5, 1.1, "1.5-2"),
        speed_note(),
    ],
    numbers=[
        Number("dip_knee", {"en": "Dip depth, knee", "uk": "Підсід, коліно"}, "°", "{v:.0f}", at="start"),
        Number("t_con", {"en": "Press time", "uk": "Час жиму"}, "s", "{v:.1f}", at="far_in"),
        Number("peak_v", {"en": "Peak speed", "uk": "Пікова швидкість"}, "m/s", "{v:.2f}", at="far_in"),
        Number("mcv", {"en": "Avg speed up", "uk": "Сер. швидкість вгору"}, "m/s", "{v:.2f}", at="far_in"),
        Number("t_hold", {"en": "Hold at the top", "uk": "Пауза вгорі"}, "s", "{v:.1f}", at="far_out"),
        Number("t_ecc", {"en": "Lowering time", "uk": "Час опускання"}, "s", "{v:.1f}", at="end"),
    ],
    live=[
        Live("elbow", {"en": "Elbow", "uk": "Лікоть"}, lambda s: M.elbow(s.body), "°", marker="elbow", check="elbow_lockout"),
        Live("torso", {"en": "Torso back", "uk": "Корпус назад"}, lambda s: M.torso_back(s.body), "°", marker="torso",
             check="lean_back", views=SIDE),
        Live("lowback", {"en": "Low back vs start", "uk": "Поперек від старту"},
             lambda s: s.extra["lowback_rel"], "mm", marker="lowback", check="low_back", fmt="{v:+.0f}", views=SIDE),
        Live("knee", {"en": "Knee", "uk": "Коліно"}, lambda s: M.knee(s.body), "°", marker="knee", check="dip_depth", views=SIDE),
        Live("forearm", {"en": "Forearm from vertical", "uk": "Передпліччя від вертикалі"},
             lambda s: np.abs(M.forearm(s.body)), "°", check="rack_forearm", views=SIDE),
        Live("midfoot", {"en": "Bar behind midfoot", "uk": "Штанга позаду стопи"},
             lambda s: -M.bar_vs_midfoot(s.body, s.bar), "cm", check="bar_midfoot", views=SIDE),
        Live("bar_tilt", {"en": "Bar tilt", "uk": "Нахил штанги"},
             lambda s: np.abs(M.bar_tilt(s.body, hand_point(s.body, "left"), hand_point(s.body, "right"))), "°",
             marker="bar_left", check="bar_level", fmt="{v:.1f}", views=FRONT),
        Live("bar_sh", {"en": "Bar vs shoulder", "uk": "Штанга від плеча"}, lambda s: s.signal, "cm", fmt="{v:+.0f}"),
    ],
)
