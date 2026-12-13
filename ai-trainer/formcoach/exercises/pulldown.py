"""Lat pulldown, filmed from behind (or the front).

Mirrors the second demo of the original build: phases pull / bottom / return /
top, and every rep flagged for the forearms sitting 24-25° off vertical with
the hands 2.5x wider than the shoulder joints -> cue: narrow the grip until the
wrists sit over the elbows.
"""
from __future__ import annotations

import numpy as np

from .. import measures as M
from ..body import angle_from_vertical
from .base import (Check, Exercise, Live, Number, Outcome, RepCtx, hand_point, lowering_check, outcome_ge,
                   outcome_le, speed_note)

FRONT = ("front",)


def _bar(body):
    return 0.5 * (hand_point(body, "left") + hand_point(body, "right"))


def _signal(body, bar):
    return bar[:, 1] - body.mid("shoulder")[:, 1]


def _forearms(body) -> np.ndarray:
    return 0.5 * (angle_from_vertical(body.j("wrist", "left"), body.j("elbow", "left"))
                  + angle_from_vertical(body.j("wrist", "right"), body.j("elbow", "right")))


def _grip(body) -> np.ndarray:
    hands = np.abs(body.j("wrist", "left")[:, 0] - body.j("wrist", "right")[:, 0])
    sh = np.abs(body.j("shoulder", "left")[:, 0] - body.j("shoulder", "right")[:, 0])
    return hands / np.maximum(sh, 1.0)


def forearms(c: RepCtx) -> Outcome:
    f = c.rep.far
    angs = [float(angle_from_vertical(c.j("wrist", s)[f], c.j("elbow", s)[f])) for s in ("left", "right")]
    return outcome_le(float(np.mean(angs)), 10.0, 18.0, "wide", {"l": angs[0], "r": angs[1]})


def grip(c: RepCtx) -> Outcome:
    return outcome_le(float(_grip(c.body)[c.rep.far]), 2.0, 2.3, "wide")


def depth(c: RepCtx) -> Outcome:
    f = c.rep.far
    return outcome_le(float(c.bar[f, 1] - c.body.mid("shoulder")[f, 1]), 12.0, 20.0, "short")


def stretch(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    a = min(float(np.max(M.elbow(c.body, s)[w])) for s in ("left", "right"))
    return outcome_ge(a, 160.0, 145.0, "short")


def symmetry(c: RepCtx) -> Outcome:
    f = c.rep.far
    return outcome_le(abs(float(c.j("wrist", "left")[f, 1] - c.j("wrist", "right")[f, 1])), 4.0, 7.0, "uneven")


def swing(c: RepCtx) -> Outcome:
    sy = c.body.mid("shoulder")[:, 1]
    base = float(np.median(sy[c.win(c.rep.start - c.frames(0.3), c.rep.start + 1)]))
    return outcome_le(float(base - np.min(sy[c.con])), 6.0, 10.0, "swing")


PULLDOWN = Exercise(
    key="pulldown", name={"en": "Lat pulldown", "uk": "Тяга верхнього блока"},
    view="front", rest="high", concentric="away", lockout_at="rest",
    tabs=[(("away",), {"en": "pull", "uk": "тяга"}), (("hold",), {"en": "bottom", "uk": "низ"}),
          (("back",), {"en": "return", "uk": "повернення"}), (("rest", "pre"), {"en": "top", "uk": "верх"})],
    bar_point=_bar, rep_signal=_signal,
    chart={"en": "Bar height vs shoulders", "uk": "Висота грифа відносно плечей"},
    description={"en": "Works the lats, teres major and biceps; rear delts and the mid-back control the shoulder blades.",
                 "uk": "Працюють найширші, великий круглий і біцепс; задні дельти й середина спини керують лопатками."},
    setup_tip={"en": "Camera behind (or in front of) the machine, centred, both arms in frame.",
               "uk": "Камера позаду (або попереду) тренажера по центру, обидві руки в кадрі."},
    checks=[
        Check("forearms", {"en": "Forearms vertical", "uk": "Вертикальні передпліччя"},
              {"en": "forearms {v:.0f}° off vertical at the bottom (L {l:.0f}°, R {r:.0f}°)",
               "uk": "передпліччя {v:.0f}° від вертикалі внизу (Л {l:.0f}°, П {r:.0f}°)"},
              {"en": "≤ 10°", "uk": "≤ 10°"},
              {"wide": {"en": "Forearms angle outward at the bottom. Narrow the grip until the wrists sit over the elbows.",
                        "uk": "Передпліччя розходяться назовні внизу. Звузьте хват, поки зап'ястя не будуть над ліктями."}},
              forearms, unit="°", at="far_out", fmt="{v:.0f}°",
              norm={"en": "wrists over the elbows at the bottom", "uk": "зап'ястя над ліктями внизу"},
              tip={"en": "Narrow the grip: wrists over elbows", "uk": "Звузьте хват: зап'ястя над ліктями"}),
        Check("grip", {"en": "Grip width", "uk": "Ширина хвату"},
              {"en": "hands {v:.1f}x the shoulder-joint width", "uk": "руки в {v:.1f} раза ширші за плечові суглоби"},
              {"en": "≤ 2.0x", "uk": "≤ 2.0x"},
              {"wide": {"en": "Grip is very wide. Bring the hands in a few cm each side.",
                        "uk": "Хват дуже широкий. Перемістіть руки на кілька см ближче з кожного боку."}},
              grip, unit="x", views=FRONT, at="far_out", fmt="{v:.1f}x",
              norm={"en": "about 1.5-2x the shoulder joints", "uk": "приблизно 1,5-2 ширини плечових суглобів"}),
        Check("depth", {"en": "Range of motion", "uk": "Амплітуда"},
              {"en": "bar {v:.0f} cm above the shoulders at the bottom", "uk": "гриф на {v:.0f} см вище плечей внизу"},
              {"en": "≤ 12 cm (to the upper chest)", "uk": "≤ 12 см (до верху грудей)"},
              {"short": {"en": "Pull the bar lower, to the upper chest, driving the elbows down.",
                         "uk": "Тягніть гриф нижче, до верху грудей, ведучи лікті вниз."}},
              depth, unit="cm", at="far_out", fmt="{v:.0f} cm",
              norm={"en": "bar to the upper chest", "uk": "гриф до верху грудей"},
              tip={"en": "Pull to the upper chest", "uk": "Тягніть до верху грудей"}),
        Check("stretch", {"en": "Full stretch at the top", "uk": "Повне розтягнення вгорі"},
              {"en": "elbows {v:.0f}° at the top", "uk": "лікті {v:.0f}° вгорі"},
              {"en": "≥ 160°", "uk": "≥ 160°"},
              {"short": {"en": "Let the arms straighten fully at the top for a full lat stretch.",
                         "uk": "Вгорі повністю випрямляйте руки, щоб розтягнути найширші."}},
              stretch, unit="°", fmt="{v:.0f}°",
              norm={"en": "arms straight at the top", "uk": "руки прямі вгорі"}),
        Check("symmetry", {"en": "Left/right symmetry", "uk": "Симетрія Л/П"},
              {"en": "hands differ {v:.1f} cm in height", "uk": "різниця висоти рук {v:.1f} см"},
              {"en": "≤ 4 cm", "uk": "≤ 4 см"},
              {"uneven": {"en": "One side leads. Pull both elbows down evenly.",
                          "uk": "Одна сторона випереджає. Тягніть обидва лікті рівномірно."}},
              symmetry, unit="cm", views=FRONT, at="far_out", fmt="{v:.1f} cm",
              norm={"en": "both sides together", "uk": "обидві сторони разом"}),
        Check("swing", {"en": "Body swing", "uk": "Розгойдування"},
              {"en": "shoulders dropped {v:.0f} cm during the pull", "uk": "плечі опустились на {v:.0f} см під час тяги"},
              {"en": "≤ 6 cm", "uk": "≤ 6 см"},
              {"swing": {"en": "Using body momentum. Keep the torso still and pull with the back.",
                         "uk": "Працюєте корпусом. Тримайте тулуб нерухомо і тягніть спиною."}},
              swing, unit="cm", views=FRONT, at="far_in", fmt="{v:.0f} cm",
              norm={"en": "torso still", "uk": "корпус нерухомий"},
              tip={"en": "Torso still, pull with the back", "uk": "Корпус нерухомо, тягніть спиною"}),
        lowering_check(1.0, 0.6, "1-2"),
        speed_note(),
    ],
    numbers=[
        Number("t_con", {"en": "Pull time", "uk": "Час тяги"}, "s", "{v:.1f}", at="far_in"),
        Number("peak_v", {"en": "Peak speed", "uk": "Пікова швидкість"}, "m/s", "{v:.2f}", at="far_in"),
        Number("mcv", {"en": "Avg pull speed", "uk": "Сер. швидкість тяги"}, "m/s", "{v:.2f}", at="far_in"),
        Number("t_hold", {"en": "Squeeze at the bottom", "uk": "Пауза внизу"}, "s", "{v:.1f}", at="far_out"),
        Number("t_ecc", {"en": "Return time", "uk": "Час повернення"}, "s", "{v:.1f}", at="end"),
    ],
    live=[
        Live("forearms", {"en": "Forearms from vertical", "uk": "Передпліччя від вертикалі"},
             lambda s: _forearms(s.body), "°", marker="elbow", check="forearms"),
        Live("grip", {"en": "Hands vs shoulder joints", "uk": "Руки / плечові суглоби"},
             lambda s: _grip(s.body), "x", marker="wrist", check="grip", fmt="{v:.1f}", views=FRONT),
        Live("shoulders", {"en": "Shoulder drop", "uk": "Опускання плечей"},
             lambda s: np.median(s.body.mid("shoulder")[:, 1]) - s.body.mid("shoulder")[:, 1], "cm",
             marker="shoulder", check="swing", fmt="{v:+.0f}", views=FRONT),
        Live("bar", {"en": "Bar vs shoulders", "uk": "Гриф від плечей"}, lambda s: s.signal, "cm", fmt="{v:+.0f}"),
    ],
)
