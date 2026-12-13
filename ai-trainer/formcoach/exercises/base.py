"""Exercise definitions and the per-rep check framework.

An exercise says:
  * where the bar is (a landmark combination) and which 1-D signal splits the
    set into reps (bar height against the shoulder line / above the floor),
  * which phase is concentric and how the four phase tabs are called
    (e.g. dip | press | lockout | lower),
  * which checks run on every rep, which numbers are reported per rep and
    which values are shown live (the numbered markers on the body).

A check is a small function that looks at one rep and returns:
  status  ok (on target) | warn (borderline) | fail (fix) | variant | note | na
  value   the measured number
  score   0-100; variant and note are "measured, not scored"
  cue     key of the coaching cue shown when the rep is off.
Each check also says *when* in the rep it can be judged ("at"), so the live
panel can show it as "waiting" until then. Thresholds live next to the check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..body import VIS_OK, Body, angle
from ..reps import Rep

L = dict  # {"en": "...", "uk": "..."}

SCORED = ("ok", "warn", "fail")
STATUS_LABEL = {
    "ok": {"en": "on target", "uk": "в нормі"},
    "warn": {"en": "borderline", "uk": "на межі"},
    "fail": {"en": "fix", "uk": "виправити"},
    "variant": {"en": "variant", "uk": "варіант"},
    "note": {"en": "note", "uk": "примітка"},
    "na": {"en": "n/a", "uk": "н/д"},
    "pending": {"en": "waiting", "uk": "очікує"},
}


_UNIT_UK = [(re.compile(r"(?<=\d) m/s\b"), " м/с"), (re.compile(r"(?<=\d) cm\b"), " см"),
            (re.compile(r"(?<=\d) mm\b"), " мм"), (re.compile(r"(?<=\d) s\b"), " с")]


_NEG_ZERO = re.compile(r"(?<![\d.])[-+](0(?:\.0+)?)(?![\d.]*[1-9])")


def localise_units(text: str, lang: str) -> str:
    text = _NEG_ZERO.sub(r"\1", text)          # "-0°" / "+0 cm" -> "0°" / "0 cm"
    if lang != "uk":
        return text
    for rx, rep in _UNIT_UK:
        text = rx.sub(rep, text)
    return text


def tr(text: L | str, lang: str) -> str:
    if isinstance(text, str):
        return text
    return text.get(lang) or text["en"]


@dataclass
class Outcome:
    status: str                 # ok | warn | fail | variant | note | na
    value: float | None = None
    args: dict = field(default_factory=dict)   # extra values for the detail template
    cue: str | None = None      # key into Check.cues
    score: float | None = None  # 0-100, None = derive from status


@dataclass
class Check:
    id: str
    name: L
    detail: L                   # format string, receives v=value and Outcome.args
    target: L                   # short norm, e.g. "≥ 168°"
    cues: dict[str, L]
    fn: Callable[["RepCtx"], Outcome]
    unit: str = ""
    views: tuple[str, ...] = ("side", "front")   # camera views in which the check is measurable
    at: str = "end"             # rep moment when it can be judged: pre | start | far_in | far_out | end
    norm: L | str = ""          # longer description of "good", for the report
    tip: L | str = ""           # short banner cue for the live panel
    fmt: L | str = "{v:.0f}{u}"  # compact value for tables, receives v and u


@dataclass
class CheckResult:
    id: str
    name: str
    status: str
    value: float | None
    unit: str
    detail: str
    target: str
    cue: str | None
    score: float | None
    at: str
    short: str                  # compact value, e.g. "166°"
    tip: str | None

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "status": self.status,
                "value": None if self.value is None else round(float(self.value), 2),
                "unit": self.unit, "detail": self.detail, "target": self.target, "cue": self.cue,
                "score": None if self.score is None else round(float(self.score), 1),
                "at": self.at, "short": self.short}


@dataclass
class Live:
    """A value shown live on the panel; with `marker`, also a numbered marker on the body."""
    id: str
    name: L
    fn: Callable[["SetCtx"], np.ndarray]     # -> (N,) series over the whole video
    unit: str
    marker: str | None = None                # "elbow", "hip", "torso", "lowback", "knee", "bar", ...
    check: str | None = None                 # check id whose status colours this value
    fmt: str = "{v:.0f}"
    views: tuple[str, ...] = ("side", "front")


@dataclass
class Number:
    """A per-rep number ("Rep 1 numbers"), revealed once its phase is over."""
    key: str                    # key in the rep metrics dict
    name: L
    unit: str
    fmt: str = "{v:.1f}"
    at: str = "end"


@dataclass
class Exercise:
    key: str
    name: L
    view: str                    # expected camera view: "side" | "front"
    rest: str                    # rest position of the rep signal: "high" | "low"
    concentric: str              # which phase is concentric: "away" | "back"
    lockout_at: str              # where joints should be fully extended: "rest" | "far"
    tabs: list[tuple[str, L]]    # 4 phase tabs: (phase key, label); keys from pre/away/hold/back/rest
    bar_point: Callable[[Body], np.ndarray]
    rep_signal: Callable[[Body, np.ndarray], np.ndarray]
    checks: list[Check]
    chart: L = ""                # title of the bar-height chart
    description: L | str = ""   # muscles worked, for the report
    setup_tip: L | str = ""
    min_rom_cm: float = 8.0
    live: list[Live] = field(default_factory=list)
    numbers: list[Number] = field(default_factory=list)
    prepare: Callable[["SetCtx"], None] | None = None          # per-set hook (pre-phase, extra metrics)
    variant: Callable[["SetCtx"], dict | None] | None = None   # recognised variant (e.g. push press)


@dataclass
class SetCtx:
    """Everything known about the set; shared by live measures and checks."""
    body: Body
    ex: Exercise
    reps: list[Rep]
    bar: np.ndarray              # (N, 2) cm
    bar_v: np.ndarray            # (N, 2) cm/s
    signal: np.ndarray           # (N,)
    metrics: list[dict]          # one dict per rep
    extra: dict = field(default_factory=dict)   # per-set series (e.g. low-back curve)

    @property
    def fps(self) -> float:
        return self.body.fps

    def frames(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.fps)))


@dataclass
class RepCtx:
    s: SetCtx
    rep: Rep
    metrics: dict

    # ---- shortcuts
    @property
    def body(self) -> Body:
        return self.s.body

    @property
    def ex(self) -> Exercise:
        return self.s.ex

    @property
    def bar(self) -> np.ndarray:
        return self.s.bar

    @property
    def reps(self) -> list[Rep]:
        return self.s.reps

    @property
    def fps(self) -> float:
        return self.s.fps

    def frames(self, seconds: float) -> int:
        return self.s.frames(seconds)

    def win(self, a: int, b: int) -> slice:
        a = max(0, min(self.body.n - 1, a))
        b = max(a + 1, min(self.body.n, b))
        return slice(a, b)

    @property
    def next_start(self) -> int:
        later = [r.pre for r in self.reps if r.index > self.rep.index]
        return later[0] if later else self.body.n

    @property
    def away(self) -> slice:
        return self.win(self.rep.start, self.rep.far_in + 1)

    @property
    def back(self) -> slice:
        return self.win(self.rep.far_out, self.rep.end + 1)

    @property
    def pre(self) -> slice:
        return self.win(self.rep.pre, self.rep.start + 1)

    @property
    def con(self) -> slice:
        return self.away if self.ex.concentric == "away" else self.back

    @property
    def ecc(self) -> slice:
        return self.back if self.ex.concentric == "away" else self.away

    @property
    def whole(self) -> slice:
        return self.win(self.rep.start, self.rep.end + 1)

    def lockout_window(self) -> slice:
        r = self.rep
        if self.ex.lockout_at == "far":
            return self.win(r.far_in - self.frames(0.15), r.far_out + self.frames(0.15) + 1)
        return self.win(r.end - self.frames(0.3), min(r.end + self.frames(0.5), self.next_start) + 1)

    def lockout_frame(self) -> int:
        """Frame of the best lockout: highest bar for lockout-at-far lifts, else the rep end."""
        w = self.lockout_window()
        if self.ex.lockout_at == "far":
            return w.start + int(np.argmax(self.bar[w, 1]))
        return self.rep.end

    # ---- body helpers (camera-facing side)
    def j(self, joint: str, side: str | None = None) -> np.ndarray:
        return self.body.j(joint, side)

    def visible(self, joint: str, side: str | None = None, sl: slice | None = None) -> bool:
        v = self.body.jvis(joint, side)
        return float(np.median(v[sl] if sl is not None else v)) >= VIS_OK

    def joint_angle(self, a: str, b: str, c: str, side: str | None = None) -> np.ndarray:
        return angle(self.j(a, side), self.j(b, side), self.j(c, side))


# ---------------------------------------------------------------- grading helpers

def grade_le(v: float, ok: float, warn: float) -> tuple[str, float]:
    """Smaller is better: on target <= ok, borderline <= warn, else fix. Returns (status, score)."""
    if v <= ok:
        return "ok", 100.0
    span = max(warn - ok, 1e-9)
    if v <= warn:
        return "warn", 100.0 - 30.0 * (v - ok) / span        # borderline: 100 -> 70
    return "fail", max(0.0, 40.0 - 40.0 * (v - warn) / span)  # fix: 40 -> 0


def grade_ge(v: float, ok: float, warn: float) -> tuple[str, float]:
    """Larger is better: on target >= ok, borderline >= warn, else fix."""
    return grade_le(-v, -ok, -warn)


def outcome_le(v: float, ok: float, warn: float, cue: str | None, args: dict | None = None) -> Outcome:
    st, sc = grade_le(v, ok, warn)
    return Outcome(st, v, args or {}, None if st == "ok" else cue, sc)


def outcome_ge(v: float, ok: float, warn: float, cue: str | None, args: dict | None = None) -> Outcome:
    st, sc = grade_ge(v, ok, warn)
    return Outcome(st, v, args or {}, None if st == "ok" else cue, sc)


# kept for older checks
def ge(v: float, ok: float, warn: float) -> str:
    return grade_ge(v, ok, warn)[0]


def le(v: float, ok: float, warn: float) -> str:
    return grade_le(v, ok, warn)[0]


DEFAULT_SCORE = {"ok": 100.0, "warn": 85.0, "fail": 30.0}


def run_checks(ctx: RepCtx, lang: str) -> list[CheckResult]:
    out = []
    for chk in ctx.ex.checks:
        if ctx.body.view not in chk.views:
            continue
        try:
            o = chk.fn(ctx)
        except Exception as e:  # a single broken check must not kill the report
            o = Outcome("na", None, {"err": str(e)})
        if o.status == "na":
            detail = {"en": "not measurable from this view", "uk": "не видно з цього ракурсу"}[
                "uk" if lang == "uk" else "en"]
            short = "–"
        else:
            try:
                detail = tr(chk.detail, lang).format(v=o.value, **o.args)
            except (KeyError, ValueError, TypeError):
                detail = "" if o.value is None else f"{o.value:.1f}{chk.unit}"
            try:
                short = localise_units(tr(chk.fmt, lang).format(v=o.value, u=chk.unit, **o.args), lang)
            except (KeyError, ValueError, TypeError):
                short = detail
        score = o.score if o.score is not None else DEFAULT_SCORE.get(o.status)
        if o.status not in SCORED:
            score = None
        cue = tr(chk.cues[o.cue], lang) if (o.cue and o.status in ("warn", "fail", "variant", "note")) else None
        tip = tr(chk.tip, lang) if (chk.tip and o.status in ("warn", "fail")) else None
        out.append(CheckResult(id=chk.id, name=tr(chk.name, lang), status=o.status, value=o.value,
                               unit=chk.unit, detail=detail, target=tr(chk.target, lang), cue=cue,
                               score=score, at=chk.at, short=short, tip=tip))
    return out


# ---------------------------------------------------------------- shared checks & measures

def speed_note() -> Check:
    """Peak concentric speed per rep. A note, not scored: drop vs the best rep = fatigue."""
    def fn(c: RepCtx) -> Outcome:
        pv = c.metrics.get("peak_v")
        best = max((m["peak_v"] for m in c.s.metrics), default=0) or 1e-9
        drop = 100.0 * (best - pv) / best
        return Outcome("note", pv, {"drop": drop}, "fatigue" if drop >= 15 else None)
    return Check(
        id="speed", unit="m/s", at="end",
        name={"en": "Peak speed up", "uk": "Пікова швидкість вгору"},
        detail={"en": "{v:.2f} m/s, {drop:.0f}% below the best rep", "uk": "{v:.2f} м/с, на {drop:.0f}% нижче за найкраще"},
        target={"en": "drop < 15%", "uk": "падіння < 15%"},
        norm={"en": "speed holds across the set", "uk": "швидкість тримається весь підхід"},
        fmt="{v:.2f} m/s",
        cues={"fatigue": {"en": "Peak speed is dropping: early fatigue. Stop 1-2 reps earlier or take 5-10% off.",
                          "uk": "Пікова швидкість падає: рання втома. Зупиняйтесь на 1-2 повторення раніше або зменшіть вагу на 5-10%."}},
        fn=fn)


def lowering_check(min_ok: float, min_warn: float, aim: str = "") -> Check:
    def fn(c: RepCtx) -> Outcome:
        return outcome_ge(c.metrics["t_ecc"], min_ok, min_warn, "fast")
    aim = aim or f"{min_ok:.1f}-{min_ok + 0.5:.1f}"
    return Check(
        id="lowering", unit="s", at="end", fmt="{v:.1f} s",
        name={"en": "Lowering time", "uk": "Час опускання"},
        detail={"en": "lowered in {v:.1f} s", "uk": "опускання {v:.1f} с"},
        target={"en": f"{aim} s", "uk": f"{aim} с"},
        norm={"en": f"controlled, {aim} s", "uk": f"під контролем, {aim} с"},
        tip={"en": f"Lower slower: {aim} s", "uk": f"Опускайте повільніше: {aim} с"},
        cues={"fast": {"en": f"Lowering is too fast. Take {aim} s on the way down and stay tight.",
                       "uk": f"Опускаєте занадто швидко. Опускайте {aim} с під контролем."}},
        fn=fn)


# backwards-compatible names
def tempo_check(min_ok: float, min_warn: float, target_txt: L | None = None) -> Check:
    return lowering_check(min_ok, min_warn)


def bar_speed_check() -> Check:
    return speed_note()


def hand_point(body: Body, side: str | None = None) -> np.ndarray:
    """Where the bar sits in the hand: between the wrist and the knuckles.
    Falls back to the wrist when the hand landmarks are unreliable."""
    side = side or body.side
    wrist = body.j("wrist", side)
    kn = 0.5 * (body.j("index", side) + body.j("pinky", side))
    hand_vis = float(np.median(np.minimum(body.jvis("index", side), body.jvis("pinky", side))))
    if hand_vis < 0.3:
        return wrist.copy()
    # knuckle landmarks jitter more than the wrist: cap the offset at 10 cm
    d = kn - wrist
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(norm > 10, d / np.maximum(norm, 1e-9) * 10, d)
    return wrist + 0.6 * d


def floor_y(body: Body) -> np.ndarray:
    """Floor height per frame: the lowest visible foot point (heel / toes), else ankle - 8 cm."""
    pts = []
    for s in ("left", "right"):
        for j in ("heel", "foot_index"):
            if float(np.median(body.jvis(j, s))) >= 0.4:
                pts.append(body.j(j, s)[:, 1])
    if pts:
        return np.min(np.stack(pts), axis=0)
    return np.minimum(body.j("ankle", "left")[:, 1], body.j("ankle", "right")[:, 1]) - 8.0


STD_NUMBERS = {
    "peak_v": Number("peak_v", {"en": "Peak speed", "uk": "Пікова швидкість"}, "m/s", "{v:.2f}"),
    "mcv": Number("mcv", {"en": "Avg speed up", "uk": "Сер. швидкість вгору"}, "m/s", "{v:.2f}"),
    "t_ecc": Number("t_ecc", {"en": "Lowering time", "uk": "Час опускання"}, "s", "{v:.1f}"),
}
