"""Exercise definitions and the per-rep check framework.

An exercise says:
  * where the bar is (a landmark combination),
  * which 1-D signal splits the set into reps and where the rest position is,
  * which phase is concentric, what the phases are called,
  * which checks to run on every rep.

A check is a small function that looks at one rep and returns a status
(ok / warn / fail / info / na), the measured value and, if something is off,
the key of a coaching cue. All thresholds live next to the check so they are
easy to read and tune.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..body import VIS_OK, Body, angle
from ..reps import Rep

L = dict  # {"en": "...", "uk": "..."}


def tr(text: L | str, lang: str) -> str:
    if isinstance(text, str):
        return text
    return text.get(lang) or text["en"]


@dataclass
class Outcome:
    status: str                 # ok | warn | fail | info | na
    value: float | None = None
    args: dict = field(default_factory=dict)   # extra values for the detail template
    cue: str | None = None      # key into Check.cues


@dataclass
class Check:
    id: str
    name: L
    detail: L                   # format string, receives v=value and Outcome.args
    target: L
    cues: dict[str, L]
    fn: Callable[["RepCtx"], Outcome]
    unit: str = ""
    views: tuple[str, ...] = ("side", "front")   # camera views in which the check is measurable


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

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "status": self.status,
                "value": None if self.value is None else round(float(self.value), 2),
                "unit": self.unit, "detail": self.detail, "target": self.target, "cue": self.cue}


@dataclass
class Exercise:
    key: str
    name: L
    view: str                    # expected camera view: "side" | "front"
    rest: str                    # rest position of the rep signal: "high" | "low"
    concentric: str              # which phase is concentric: "away" | "back"
    lockout_at: str              # where joints should be fully extended: "rest" | "far"
    phases: dict[str, L]         # labels for away / hold / back / rest
    bar_point: Callable[[Body], np.ndarray]
    rep_signal: Callable[[Body, np.ndarray], np.ndarray]
    checks: list[Check]
    setup_tip: L = ""
    min_rom_cm: float = 8.0


@dataclass
class RepCtx:
    body: Body
    ex: Exercise
    rep: Rep
    reps: list[Rep]
    bar: np.ndarray              # (N, 2) cm
    bar_v: np.ndarray            # (N, 2) cm/s
    metrics: dict

    # ---- frames & windows
    @property
    def fps(self) -> float:
        return self.body.fps

    def frames(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.fps)))

    def win(self, a: int, b: int) -> slice:
        a = max(0, min(self.body.n - 1, a))
        b = max(a + 1, min(self.body.n, b))
        return slice(a, b)

    @property
    def next_start(self) -> int:
        later = [r.start for r in self.reps if r.index > self.rep.index]
        return later[0] if later else self.body.n

    @property
    def prev_end(self) -> int:
        earlier = [r.end for r in self.reps if r.index < self.rep.index]
        return earlier[-1] if earlier else 0

    @property
    def away(self) -> slice:
        return self.win(self.rep.start, self.rep.far_in + 1)

    @property
    def back(self) -> slice:
        return self.win(self.rep.far_out, self.rep.end + 1)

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

    # ---- body helpers (camera-facing side)
    def j(self, joint: str, side: str | None = None) -> np.ndarray:
        return self.body.j(joint, side)

    def visible(self, joint: str, side: str | None = None, sl: slice | None = None) -> bool:
        v = self.body.jvis(joint, side)
        return float(np.median(v[sl] if sl is not None else v)) >= VIS_OK

    def joint_angle(self, a: str, b: str, c: str, side: str | None = None) -> np.ndarray:
        return angle(self.j(a, side), self.j(b, side), self.j(c, side))


# ---------------------------------------------------------------- grading helpers

def ge(v: float, ok: float, warn: float) -> str:
    return "ok" if v >= ok else ("warn" if v >= warn else "fail")


def le(v: float, ok: float, warn: float) -> str:
    return "ok" if v <= ok else ("warn" if v <= warn else "fail")


def worst(*statuses: str) -> str:
    order = ["na", "info", "ok", "warn", "fail"]
    return max(statuses, key=order.index)


def run_checks(ctx: RepCtx, lang: str) -> list[CheckResult]:
    out = []
    for chk in ctx.ex.checks:
        try:
            o = chk.fn(ctx) if ctx.body.view in chk.views else Outcome("na")
        except Exception as e:  # a single broken check must not kill the report
            o = Outcome("na", None, {"err": str(e)})
        if o.status == "na":
            detail = {"en": "not measurable from this view", "uk": "не видно з цього ракурсу"}[
                "uk" if lang == "uk" else "en"]
        else:
            try:
                detail = tr(chk.detail, lang).format(v=o.value, **o.args)
            except (KeyError, ValueError, TypeError):
                detail = "" if o.value is None else f"{o.value:.1f}{chk.unit}"
        cue = tr(chk.cues[o.cue], lang) if (o.cue and o.status in ("warn", "fail", "info")) else None
        out.append(CheckResult(id=chk.id, name=tr(chk.name, lang), status=o.status, value=o.value,
                               unit=chk.unit, detail=detail, target=tr(chk.target, lang), cue=cue))
    return out


# ---------------------------------------------------------------- shared checks

def bar_speed_check() -> Check:
    def fn(c: RepCtx) -> Outcome:
        pct = c.metrics.get("pct_best")
        if pct is None:
            return Outcome("na")
        st = ge(pct, 80, 65)
        return Outcome(st, pct, {"mcv": c.metrics["mcv"]}, None if st == "ok" else "slow")
    return Check(
        id="bar_speed", unit="%",
        name={"en": "Bar speed", "uk": "Швидкість штанги"},
        detail={"en": "{mcv:.2f} m/s, {v:.0f}% of best rep", "uk": "{mcv:.2f} м/с, {v:.0f}% від найкращого"},
        target={"en": "≥ 80% of best rep", "uk": "≥ 80% від найкращого"},
        cues={"slow": {"en": "Bar slowed a lot: you are close to failure. Stop the set here or drop the load 5-10% next set.",
                       "uk": "Штанга сильно сповільнилась: ви близько до відмови. Завершуйте підхід або зменшіть вагу на 5-10%."}},
        fn=fn)


def tempo_check(min_ok: float, min_warn: float, target_txt: L | None = None) -> Check:
    def fn(c: RepCtx) -> Outcome:
        t = c.metrics["t_ecc"]
        st = ge(t, min_ok, min_warn)
        return Outcome(st, t, {}, None if st == "ok" else "fast")
    return Check(
        id="eccentric", unit="s",
        name={"en": "Lowering control", "uk": "Контроль негативу"},
        detail={"en": "eccentric {v:.1f} s", "uk": "негативна фаза {v:.1f} с"},
        target=target_txt or {"en": f"≥ {min_ok:.1f} s", "uk": f"≥ {min_ok:.1f} с"},
        cues={"fast": {"en": f"Lowering is too fast. Take {min_ok:.1f}-{min_ok + 0.5:.1f} s on the way down and stay tight.",
                       "uk": f"Опускаєте занадто швидко. Опускайте {min_ok:.1f}-{min_ok + 0.5:.1f} с під контролем."}},
        fn=fn)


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
