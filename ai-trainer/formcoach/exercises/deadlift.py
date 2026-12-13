"""Conventional deadlift: front view (as in the original demo) or side view.

Front view, live: bar tilt, hips off the centre line, shoulder tilt vs
standing, knees vs feet width, bar above the floor. Side view: bar over
mid-foot, shoulders vs bar, hips rising first, straight arms, lockout, no
hyperextension, bar path.
"""
from __future__ import annotations

import numpy as np

from .. import measures as M
from ..body import midfoot
from .base import (Check, Exercise, Live, Number, Outcome, RepCtx, SetCtx, floor_y, hand_point,
                   lowering_check, outcome_ge, outcome_le, speed_note)

SIDE, FRONT = ("side",), ("front",)


def _bar(body):
    if body.view == "front":
        return 0.5 * (hand_point(body, "left") + hand_point(body, "right"))
    return hand_point(body)


def _signal(body, bar):
    return bar[:, 1] - floor_y(body)          # bar height above the floor


def prepare(s: SetCtx) -> None:
    """Still-on-the-floor time before each pull; standing shoulder tilt for the front view."""
    v = np.abs(s.bar_v[:, 1])
    prev_end = 0
    for r, m in zip(s.reps, s.metrics):
        i = r.start
        while i > prev_end and v[i - 1] < 4.0:      # cm/s
            i -= 1
        r.pre = i
        m["t_still"] = round((r.start - i) / s.fps, 2)
        prev_end = r.end + 1
    tilt = M.shoulder_tilt(s.body)
    holds = [tilt[r.far_in:r.far_out + 1] for r in s.reps]
    s.extra["standing_shoulder_tilt"] = float(np.median(np.concatenate(holds))) if holds else float(np.median(tilt))


def _hands(body):
    return hand_point(body, "left"), hand_point(body, "right")


# ---------------------------------------------------------------- front-view checks

def bar_tilt(c: RepCtx) -> Outcome:
    l, r = _hands(c.body)
    t = M.bar_tilt(c.body, l, r)[c.con]
    k = int(np.argmax(np.abs(t)))
    return outcome_le(abs(float(t[k])), 3.0, 6.0, "tilt")


def hips_centre(c: RepCtx) -> Outcome:
    h = M.hips_off_centre(c.body)[c.con]
    k = int(np.argmax(np.abs(h)))
    o = outcome_le(abs(float(h[k])), 3.0, 6.0, "shift")
    o.value = float(h[k])
    return o


def shoulder_level(c: RepCtx) -> Outcome:
    t = M.shoulder_tilt(c.body)[c.con] - c.s.extra["standing_shoulder_tilt"]
    k = int(np.argmax(np.abs(t)))
    return outcome_le(abs(float(t[k])), 3.0, 6.0, "twist")


def knees_track(c: RepCtx) -> Outcome:
    d = float(np.min(M.knees_vs_feet(c.body)[c.con]))
    return outcome_ge(d, -3.0, -7.0, "cave")


def stand_tall(c: RepCtx) -> Outcome:
    sh = c.body.mid("shoulder")[:, 1]
    best = float(np.max([np.max(sh[r.far_in:r.far_out + 1]) for r in c.reps]))
    top = float(np.max(sh[c.lockout_window()]))
    return outcome_ge(top - best, -2.0, -5.0, "soft")


# ---------------------------------------------------------------- side-view checks

def over_midfoot(c: RepCtx) -> Outcome:
    if not c.visible("ankle") or not c.visible("heel"):
        return Outcome("na")
    d = float(M.bar_vs_midfoot(c.body, c.bar)[c.rep.start])
    o = outcome_le(abs(d), 6.0, 12.0, "front" if d > 0 else "behind")   # hand landmarks are noisy at the plates
    o.value = d
    return o


def shoulders(c: RepCtx) -> Outcome:
    f = c.rep.start
    d = float((c.j("shoulder")[f, 0] - c.bar[f, 0]) * c.body.facing)
    if d < -3:
        return Outcome("warn", d, {}, "behind", 80.0)
    if d > 12:
        return Outcome("warn", d, {}, "ahead", 80.0)
    return Outcome("ok", d)


def hips_first(c: RepCtx) -> Outcome:
    s = c.con
    n = max(2, int(0.35 * (s.stop - s.start)))
    a, b = s.start, s.start + n
    hip_rise = float(c.j("hip")[b, 1] - c.j("hip")[a, 1])
    sh_rise = float(c.j("shoulder")[b, 1] - c.j("shoulder")[a, 1])
    return outcome_le(hip_rise / max(sh_rise, 0.5), 1.4, 1.8, "hips")


def arms(c: RepCtx) -> Outcome:
    return outcome_ge(float(np.min(M.elbow(c.body)[c.con])), 160.0, 150.0, "bent")


def lockout(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    hip = float(np.max(M.hip(c.body)[w]))
    knee = float(np.max(M.knee(c.body)[w]))
    return outcome_ge(min(hip, knee), 168.0, 158.0, "soft", {"hip": hip, "knee": knee})


def layback(c: RepCtx) -> Outcome:
    back = float(np.max(M.torso_back(c.body)[c.lockout_window()]))
    # MediaPipe puts the hip point slightly forward: ~5-8° reads as "back" when upright
    o = outcome_le(max(back, 0.0), 12.0, 20.0, "hyper")
    o.value = back
    return o


def bar_path(c: RepCtx) -> Outcome:
    x = c.bar[c.con, 0]
    return outcome_le(float(np.max(x) - np.min(x)), 5.0, 10.0, "away")


DEADLIFT = Exercise(
    key="deadlift", name={"en": "Deadlift", "uk": "Станова тяга"},
    view="front", rest="low", concentric="away", lockout_at="far",
    tabs=[(("pre", "rest"), {"en": "floor", "uk": "підлога"}), (("away",), {"en": "pull", "uk": "тяга"}),
          (("hold",), {"en": "lockout", "uk": "фіксація"}), (("back",), {"en": "lower", "uk": "опускання"})],
    bar_point=_bar, rep_signal=_signal, min_rom_cm=15.0, prepare=prepare,
    chart={"en": "Bar height above the floor", "uk": "Висота штанги над підлогою"},
    description={"en": "Works the glutes, hamstrings and back extensors; the lats keep the bar close and the grip holds it.",
                 "uk": "Працюють сідниці, задня поверхня стегна і розгиначі спини; найширші тримають гриф близько, хват — утримує."},
    setup_tip={"en": "Front view: camera at hip height, centred, whole body and both plates in frame. "
                     "Side view works too (bar path, hips, lockout).",
               "uk": "Спереду: камера на рівні таза по центру, у кадрі все тіло й обидва диски. "
                     "Збоку теж можна (траєкторія, таз, фіксація)."},
    checks=[
        # front view
        Check("bar_tilt", {"en": "Bar level", "uk": "Гриф рівно"},
              {"en": "bar tilted up to {v:.1f}° in the pull", "uk": "гриф нахилявся до {v:.1f}° у тязі"},
              {"en": "≤ 3°", "uk": "≤ 3°"},
              {"tilt": {"en": "The bar tilts: one side leads. Even grip, push the floor evenly with both feet.",
                        "uk": "Гриф перекошується: одна сторона випереджає. Рівний хват, тисніть підлогу обома ногами."}},
              bar_tilt, unit="°", views=FRONT, at="far_in", fmt="{v:.1f}°",
              norm={"en": "bar level, both sides together", "uk": "гриф рівно, обидві сторони разом"},
              tip={"en": "Keep the bar level", "uk": "Тримайте гриф рівно"}),
        Check("hips_centre", {"en": "Hips on the centre line", "uk": "Таз по центру"},
              {"en": "hips {v:+.1f} cm off the centre of the feet", "uk": "таз {v:+.1f} см від центру стоп"},
              {"en": "≤ 3 cm", "uk": "≤ 3 см"},
              {"shift": {"en": "The hips shift to one side. Weight even on both feet, hips square.",
                         "uk": "Таз зміщується вбік. Вага рівно на обох стопах, таз рівно."}},
              hips_centre, unit="cm", views=FRONT, at="far_in", fmt="{v:+.1f} cm",
              norm={"en": "hips over the centre of the feet", "uk": "таз над центром стоп"},
              tip={"en": "Hips square over the feet", "uk": "Таз рівно над стопами"}),
        Check("shoulder_level", {"en": "Shoulders level", "uk": "Плечі рівно"},
              {"en": "shoulder tilt {v:.1f}° vs standing", "uk": "нахил плечей {v:.1f}° відносно стійки"},
              {"en": "≤ 3°", "uk": "≤ 3°"},
              {"twist": {"en": "Shoulders tilt in the pull: the torso twists. Pull both sides evenly.",
                         "uk": "Плечі перекошуються в тязі: корпус скручується. Тягніть обидві сторони рівно."}},
              shoulder_level, unit="°", views=FRONT, at="far_in", fmt="{v:.1f}°",
              norm={"en": "shoulders level, no twist", "uk": "плечі рівно, без скручування"},
              tip={"en": "Shoulders level", "uk": "Плечі рівно"}),
        Check("knees_track", {"en": "Knees over the feet", "uk": "Коліна над стопами"},
              {"en": "knees {v:+.0f} cm vs feet width", "uk": "коліна {v:+.0f} см відносно ширини стоп"},
              {"en": "≥ -3 cm", "uk": "≥ -3 см"},
              {"cave": {"en": "Knees cave in. Push the knees out over the toes as you leave the floor.",
                        "uk": "Коліна заходять всередину. Розводьте коліна над носками на відриві."}},
              knees_track, unit="cm", views=FRONT, at="far_in", fmt="{v:+.0f} cm",
              norm={"en": "knees track over the feet", "uk": "коліна йдуть над стопами"},
              tip={"en": "Knees out over the toes", "uk": "Коліна над носками"}),
        Check("stand_tall", {"en": "Full lockout", "uk": "Повна фіксація"},
              {"en": "shoulders {v:+.0f} cm vs the best lockout", "uk": "плечі {v:+.0f} см відносно найкращої фіксації"},
              {"en": "≥ -2 cm", "uk": "≥ -2 см"},
              {"soft": {"en": "Not standing all the way up. Finish tall: hips through, shoulders up.",
                        "uk": "Не випрямляєтесь до кінця. Завершуйте рівно: таз уперед, плечі вгору."}},
              stand_tall, unit="cm", views=FRONT, at="far_out", fmt="{v:+.0f} cm",
              norm={"en": "stands fully tall every rep", "uk": "повне випрямлення щоразу"},
              tip={"en": "Finish tall", "uk": "Випрямляйтесь повністю"}),
        # side view
        Check("over_midfoot", {"en": "Bar over mid-foot (start)", "uk": "Гриф над серединою стопи (старт)"},
              {"en": "{v:+.0f} cm from mid-foot", "uk": "{v:+.0f} см від середини стопи"},
              {"en": "±6 cm", "uk": "±6 см"},
              {"front": {"en": "Bar starts too far out. Step in so the bar is over the middle of your foot.",
                         "uk": "Гриф на старті задалеко. Підійдіть, щоб гриф був над серединою стопи."},
               "behind": {"en": "Bar starts too close. Set it over mid-foot.",
                          "uk": "Гриф на старті надто близько. Ставте над серединою стопи."}},
              over_midfoot, unit="cm", views=SIDE, at="start", fmt="{v:+.0f} cm",
              norm={"en": "bar over the middle of the foot", "uk": "гриф над серединою стопи"},
              tip={"en": "Bar over mid-foot", "uk": "Гриф над серединою стопи"}),
        Check("shoulders", {"en": "Shoulders vs bar (start)", "uk": "Плечі відносно грифа (старт)"},
              {"en": "shoulders {v:+.0f} cm ahead of bar", "uk": "плечі {v:+.0f} см попереду грифа"},
              {"en": "0-12 cm ahead", "uk": "0-12 см попереду"},
              {"behind": {"en": "Shoulders behind the bar: hips too low. Raise the hips until shoulders are just in front.",
                          "uk": "Плечі позаду грифа: таз занизько. Підніміть таз, щоб плечі були трохи попереду."},
               "ahead": {"en": "Shoulders far ahead of the bar. Hips down a bit, pull the bar into the shins.",
                         "uk": "Плечі сильно попереду грифа. Трохи опустіть таз, притягніть гриф до гомілок."}},
              shoulders, unit="cm", views=SIDE, at="start", fmt="{v:+.0f} cm",
              norm={"en": "shoulders just in front of the bar", "uk": "плечі трохи попереду грифа"}),
        Check("hips_first", {"en": "Hips rising first", "uk": "Таз іде першим"},
              {"en": "hips rose {v:.1f}x faster than shoulders", "uk": "таз піднімався в {v:.1f} раза швидше за плечі"},
              {"en": "≤ 1.4x", "uk": "≤ 1.4x"},
              {"hips": {"en": "Hips shoot up off the floor. Push the floor away, chest and hips rise together.",
                        "uk": "Таз вистрілює з підлоги. Відштовхуйте підлогу, груди і таз ідуть разом."}},
              hips_first, unit="x", views=SIDE, at="far_in", fmt="{v:.1f}x",
              norm={"en": "chest and hips rise together", "uk": "груди і таз ідуть разом"},
              tip={"en": "Chest and hips together", "uk": "Груди і таз разом"}),
        Check("arms", {"en": "Straight arms", "uk": "Прямі руки"},
              {"en": "min elbow {v:.0f}° during the pull", "uk": "мін. лікоть {v:.0f}° під час тяги"},
              {"en": "≥ 160°", "uk": "≥ 160°"},
              {"bent": {"en": "Elbows bend during the pull. Arms are hooks: keep them long.",
                        "uk": "Лікті згинаються під час тяги. Руки — гаки: тримайте прямими."}},
              arms, unit="°", views=SIDE, at="far_in", fmt="{v:.0f}°",
              norm={"en": "arms long, no bicep pull", "uk": "руки прямі, без підтягування"}),
        Check("lockout", {"en": "Lockout", "uk": "Фіксація"},
              {"en": "hip {hip:.0f}°, knee {knee:.0f}° at top", "uk": "таз {hip:.0f}°, коліно {knee:.0f}° вгорі"},
              {"en": "both ≥ 168°", "uk": "обидва ≥ 168°"},
              {"soft": {"en": "Incomplete lockout. Finish with glutes: stand tall, hips through.",
                        "uk": "Неповна фіксація. Дотискайте сідницями: станьте рівно, таз уперед."}},
              lockout, unit="°", views=SIDE, at="far_out", fmt="{v:.0f}°",
              norm={"en": "hips and knees straight", "uk": "таз і коліна прямі"},
              tip={"en": "Finish with the glutes", "uk": "Дотискайте сідницями"}),
        Check("layback", {"en": "No hyperextension", "uk": "Без переразгинання"},
              {"en": "leaned back {v:.0f}° at lockout", "uk": "відхилення назад {v:.0f}° вгорі"},
              {"en": "≤ 12°", "uk": "≤ 12°"},
              {"hyper": {"en": "Leaning back at the top. Stand straight: ribs down, glutes squeezed.",
                         "uk": "Відхиляєтесь назад вгорі. Станьте рівно: ребра вниз, сідниці напружені."}},
              layback, unit="°", views=SIDE, at="far_out", fmt="{v:.0f}°",
              norm={"en": "stands straight, no lean-back", "uk": "рівно, без відхилення назад"}),
        Check("bar_path", {"en": "Bar path", "uk": "Траєкторія"},
              {"en": "{v:.0f} cm horizontal travel", "uk": "{v:.0f} см горизонтального руху"},
              {"en": "≤ 5 cm", "uk": "≤ 5 см"},
              {"away": {"en": "Bar drifts away from the legs. Drag it up the shins and thighs.",
                        "uk": "Гриф відходить від ніг. Ведіть його по гомілках і стегнах."}},
              bar_path, unit="cm", views=SIDE, at="far_in", fmt="{v:.0f} cm",
              norm={"en": "bar close, straight up", "uk": "гриф близько, строго вгору"},
              tip={"en": "Drag the bar up the legs", "uk": "Ведіть гриф по ногах"}),
        lowering_check(0.8, 0.4, "0.8-1.5"),
        speed_note(),
    ],
    numbers=[
        Number("t_still", {"en": "Still on the floor", "uk": "На підлозі"}, "s", "{v:.1f}", at="start"),
        Number("t_con", {"en": "Pull time", "uk": "Час тяги"}, "s", "{v:.1f}", at="far_in"),
        Number("peak_v", {"en": "Peak speed", "uk": "Пікова швидкість"}, "m/s", "{v:.2f}", at="far_in"),
        Number("mcv", {"en": "Avg speed up", "uk": "Сер. швидкість вгору"}, "m/s", "{v:.2f}", at="far_in"),
        Number("t_ecc", {"en": "Lowering time", "uk": "Час опускання"}, "s", "{v:.1f}", at="end"),
    ],
    live=[
        # front view
        Live("bar_tilt", {"en": "Bar tilt", "uk": "Нахил грифа"},
             lambda s: np.abs(M.bar_tilt(s.body, *_hands(s.body))), "°", marker="bar_left", check="bar_tilt",
             fmt="{v:.1f}", views=FRONT),
        Live("hips", {"en": "Hips off the centre line", "uk": "Таз від центру"},
             lambda s: np.abs(M.hips_off_centre(s.body)), "cm", marker="hip", check="hips_centre", fmt="{v:.1f}",
             views=FRONT),
        Live("sh_tilt", {"en": "Shoulder tilt vs standing", "uk": "Нахил плечей від стійки"},
             lambda s: np.abs(M.shoulder_tilt(s.body) - s.extra["standing_shoulder_tilt"]), "°", marker="shoulder",
             check="shoulder_level", fmt="{v:.1f}", views=FRONT),
        Live("knees", {"en": "Knees vs feet width", "uk": "Коліна від ширини стоп"},
             lambda s: M.knees_vs_feet(s.body), "cm", marker="knee", check="knees_track", fmt="{v:+.0f}", views=FRONT),
        Live("floor", {"en": "Bar above the floor", "uk": "Штанга над підлогою"}, lambda s: s.signal, "cm",
             views=FRONT),
        # side view
        Live("hip_angle", {"en": "Hip", "uk": "Таз"}, lambda s: M.hip(s.body), "°", marker="hip", check="lockout",
             views=SIDE),
        Live("knee_angle", {"en": "Knee", "uk": "Коліно"}, lambda s: M.knee(s.body), "°", marker="knee", views=SIDE),
        Live("elbow_s", {"en": "Elbow", "uk": "Лікоть"}, lambda s: M.elbow(s.body), "°", marker="elbow", check="arms",
             views=SIDE),
        Live("midfoot", {"en": "Bar vs midfoot", "uk": "Гриф від стопи"},
             lambda s: M.bar_vs_midfoot(s.body, s.bar), "cm", check="over_midfoot", fmt="{v:+.0f}", views=SIDE),
        Live("floor_s", {"en": "Bar above the floor", "uk": "Штанга над підлогою"}, lambda s: s.signal, "cm",
             views=SIDE),
    ],
)
