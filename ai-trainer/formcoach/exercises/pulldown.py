"""Lat pulldown, filmed from behind (or the front).

Mirrors the second demo of the original build: phases pull / bottom / return /
top, and every rep flagged for the forearms sitting 24-25° off vertical with
the hands 2.5x wider than the shoulder joints -> cue: narrow the grip until the
wrists sit over the elbows.
"""
from __future__ import annotations

import numpy as np

from ..body import angle_from_vertical
from .base import Check, Exercise, Outcome, RepCtx, bar_speed_check, ge, hand_point, le, tempo_check


def _bar(body):
    return 0.5 * (hand_point(body, "left") + hand_point(body, "right"))


def _signal(body, bar):
    return bar[:, 1] - body.mid("shoulder")[:, 1]


def forearms(c: RepCtx) -> Outcome:
    f = c.rep.far
    angs = [float(angle_from_vertical(c.j("wrist", s)[f], c.j("elbow", s)[f])) for s in ("left", "right")]
    a = float(np.mean(angs))
    st = le(a, 10.0, 18.0)
    return Outcome(st, a, {"l": angs[0], "r": angs[1]}, None if st == "ok" else "wide")


def grip(c: RepCtx) -> Outcome:
    f = c.rep.far
    hands = abs(float(c.j("wrist", "left")[f, 0] - c.j("wrist", "right")[f, 0]))
    sh = abs(float(c.j("shoulder", "left")[f, 0] - c.j("shoulder", "right")[f, 0]))
    r = hands / max(sh, 1.0)
    st = le(r, 2.0, 2.3)
    return Outcome(st, r, {}, None if st == "ok" else "wide")


def depth(c: RepCtx) -> Outcome:
    f = c.rep.far
    d = float(c.bar[f, 1] - c.body.mid("shoulder")[f, 1])
    st = le(d, 12.0, 20.0)
    return Outcome(st, d, {}, None if st == "ok" else "short")


def stretch(c: RepCtx) -> Outcome:
    w = c.lockout_window()
    a = min(float(np.max(c.joint_angle("shoulder", "elbow", "wrist", s)[w])) for s in ("left", "right"))
    st = ge(a, 160, 145)
    return Outcome(st, a, {}, None if st == "ok" else "short")


def symmetry(c: RepCtx) -> Outcome:
    f = c.rep.far
    dy = abs(float(c.j("wrist", "left")[f, 1] - c.j("wrist", "right")[f, 1]))
    st = le(dy, 4.0, 7.0)
    return Outcome(st, dy, {}, None if st == "ok" else "uneven")


def swing(c: RepCtx) -> Outcome:
    sy = c.body.mid("shoulder")[:, 1]
    base = float(np.median(sy[c.win(c.rep.start - c.frames(0.3), c.rep.start + 1)]))
    drop = float(base - np.min(sy[c.con]))
    st = le(drop, 6.0, 10.0)
    return Outcome(st, drop, {}, None if st == "ok" else "swing")


PULLDOWN = Exercise(
    key="pulldown", name={"en": "Lat pulldown", "uk": "Тяга верхнього блока"},
    view="front", rest="high", concentric="away", lockout_at="rest",
    phases={"away": {"en": "PULL", "uk": "ТЯГА"}, "hold": {"en": "BOTTOM", "uk": "НИЗ"},
            "back": {"en": "RETURN", "uk": "ПОВЕРНЕННЯ"}, "rest": {"en": "TOP", "uk": "ВЕРХ"}},
    bar_point=_bar, rep_signal=_signal,
    setup_tip={"en": "Camera behind (or in front of) the machine, centred, both arms in frame.",
               "uk": "Камера позаду (або попереду) тренажера по центру, обидві руки в кадрі."},
    checks=[
        Check("forearms", {"en": "Forearms vertical", "uk": "Вертикальні передпліччя"},
              {"en": "forearms {v:.0f}° off vertical at bottom (L {l:.0f}°, R {r:.0f}°)",
               "uk": "передпліччя {v:.0f}° від вертикалі внизу (Л {l:.0f}°, П {r:.0f}°)"},
              {"en": "≤ 10°", "uk": "≤ 10°"},
              {"wide": {"en": "Forearms angle outward at the bottom. Narrow the grip until the wrists sit over the elbows.",
                        "uk": "Передпліччя розходяться назовні внизу. Звузьте хват, поки зап'ястя не будуть над ліктями."}},
              forearms, unit="°"),
        Check("grip", {"en": "Grip width", "uk": "Ширина хвату"},
              {"en": "hands {v:.1f}x shoulder-joint width", "uk": "руки в {v:.1f} раза ширші за плечові суглоби"},
              {"en": "≤ 2.0x", "uk": "≤ 2.0x"},
              {"wide": {"en": "Grip is very wide. Bring the hands in a few cm each side.",
                        "uk": "Хват дуже широкий. Перемістіть руки на кілька см ближче з кожного боку."}},
              grip, unit="x", views=("front",)),
        Check("depth", {"en": "Range of motion", "uk": "Амплітуда"},
              {"en": "bar {v:.0f} cm above shoulders at bottom", "uk": "гриф на {v:.0f} см вище плечей внизу"},
              {"en": "≤ 12 cm (to upper chest)", "uk": "≤ 12 см (до верху грудей)"},
              {"short": {"en": "Pull the bar lower, to the upper chest, driving the elbows down.",
                         "uk": "Тягніть гриф нижче, до верху грудей, ведучи лікті вниз."}},
              depth, unit="cm"),
        Check("stretch", {"en": "Full stretch at top", "uk": "Повне розтягнення вгорі"},
              {"en": "elbows {v:.0f}° at top", "uk": "лікті {v:.0f}° вгорі"},
              {"en": "≥ 160°", "uk": "≥ 160°"},
              {"short": {"en": "Let the arms straighten fully at the top for a full lat stretch.",
                         "uk": "Вгорі повністю випрямляйте руки, щоб розтягнути найширші."}},
              stretch, unit="°"),
        Check("symmetry", {"en": "Left/right symmetry", "uk": "Симетрія Л/П"},
              {"en": "hands differ {v:.1f} cm in height", "uk": "різниця висоти рук {v:.1f} см"},
              {"en": "≤ 4 cm", "uk": "≤ 4 см"},
              {"uneven": {"en": "One side leads. Pull both elbows down evenly.",
                          "uk": "Одна сторона випереджає. Тягніть обидва лікті рівномірно."}},
              symmetry, unit="cm", views=("front",)),
        Check("swing", {"en": "Body swing", "uk": "Розгойдування"},
              {"en": "shoulders dropped {v:.0f} cm during the pull", "uk": "плечі опустились на {v:.0f} см під час тяги"},
              {"en": "≤ 6 cm", "uk": "≤ 6 см"},
              {"swing": {"en": "Using body momentum. Keep the torso still and pull with the back.",
                         "uk": "Працюєте корпусом. Тримайте тулуб нерухомо і тягніть спиною."}},
              swing, unit="cm", views=("front",)),
        tempo_check(1.0, 0.6),
        bar_speed_check(),
    ],
)
