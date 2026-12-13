"""Step 3: split a set into reps and phases from one 1-D signal.

The signal is the bar height relative to a body reference (usually the
shoulder line). Turning points are found with a zigzag filter: a reversal only
counts once the bar has moved back by at least a minimum swing (hysteresis),
so noise cannot create phantom reps. A rep is rest -> turnaround -> rest.

For every rep we then find four phase boundaries:

    start      the bar leaves the rest position
    far_in     the bar arrives at the turnaround (bottom of a bench / squat)
    far_out    the bar leaves the turnaround
    end        the bar is back at the rest position

`away` = [start, far_in], `hold` = [far_in, far_out], `back` = [far_out, end].
Whether `away` is the eccentric or the concentric depends on the exercise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .signal import odd_window, savgol



@dataclass
class Rep:
    index: int
    start: int
    far_in: int
    far: int
    far_out: int
    end: int
    rest_before: int   # turning point (rest) before this rep
    rest_after: int    # turning point (rest) after this rep
    pre: int = -1      # start of an optional preparatory phase (push-press dip, still on the floor)

    def __post_init__(self):
        if self.pre < 0:
            self.pre = self.start

    def to_dict(self) -> dict:
        return asdict(self)


def zigzag(s: np.ndarray, swing: float) -> list[tuple[int, str]]:
    """Alternating turning points of `s` whose swings are at least `swing`.

    Returns [(index, kind)] with kind in {"min", "max"}; the last pivot can be
    "max_open" / "min_open" when the data ends before it is confirmed.
    """
    n = len(s)
    piv: list[tuple[int, str]] = []
    i_max = i_min = 0
    trend = 0          # 0 unknown, +1 rising (tracking a max), -1 falling (tracking a min)
    for i in range(1, n):
        if trend == 0:
            if s[i] > s[i_max]:
                i_max = i
            if s[i] < s[i_min]:
                i_min = i
            if s[i_max] - s[i_min] >= swing:
                if i_min < i_max:
                    piv.append((i_min, "min"))
                    trend = 1
                else:
                    piv.append((i_max, "max"))
                    trend = -1
        elif trend == 1:
            if s[i] > s[i_max]:
                i_max = i
            elif s[i_max] - s[i] >= swing:
                piv.append((i_max, "max"))
                trend, i_min = -1, i
        else:
            if s[i] < s[i_min]:
                i_min = i
            elif s[i] - s[i_min] >= swing:
                piv.append((i_min, "min"))
                trend, i_max = 1, i
    if trend == 1:
        piv.append((i_max, "max_open"))
    elif trend == -1:
        piv.append((i_min, "min_open"))
    return piv


def _edge(v: np.ndarray, peak: int, stop: int, thr: float) -> int:
    """Walk from the fastest frame toward `stop` until speed drops below thr."""
    step = 1 if stop >= peak else -1
    for i in range(peak, stop + step, step):
        if abs(v[i]) < thr:
            return i
    return stop


def segment_reps(sig: np.ndarray, fps: float, rest: str = "high", min_rom: float = 8.0,
                 rel_swing: float = 0.35, v_frac: float = 0.1, min_dur_s: float = 0.4,
                 min_return: float = 0.7) -> list[Rep]:
    """Find complete reps in a 1-D signal (cm).

    The signal is flipped so that the turnaround is a maximum. A rep is a
    min -> max -> min triple of zigzag pivots, i.e. the bar left the rest
    position, turned around and came back. Thresholds are relative to each
    rep's own amplitude, so a drifting rest position (re-gripping, breathing,
    a lower un-rack) does not merge or drop reps.

    Phase edges use bar speed, as velocity-based training does: a phase starts
    and ends where the speed falls below `v_frac` of that phase's peak speed.
    """
    s = -np.asarray(sig, float) if rest == "high" else np.asarray(sig, float)
    n = len(s)
    if n < 5:
        return []
    rng = float(np.percentile(s, 98) - np.percentile(s, 2))
    swing = max(min_rom, rel_swing * rng)
    if rng < min_rom:
        return []
    piv = zigzag(s, swing)
    v = savgol(s, odd_window(fps, 0.2), 2, deriv=1, dt=1.0 / fps)
    reps: list[Rep] = []
    for k, (i_far, kind) in enumerate(piv):
        if kind != "max" or k == 0 or piv[k - 1][1] != "min" or k + 1 >= len(piv):
            continue
        a, (b, kb) = piv[k - 1][0], piv[k + 1]
        amp_a, amp_b = s[i_far] - s[a], s[i_far] - s[b]
        if kb == "min_open" and amp_b < min_return * amp_a:
            continue          # the video ends before the bar is back: incomplete rep
        if kb not in ("min", "min_open"):
            continue
        pa = a + int(np.argmax(v[a:i_far + 1]))          # fastest frame going out
        pb = i_far + int(np.argmin(v[i_far:b + 1]))      # fastest frame coming back
        thr_a = max(v_frac * abs(v[pa]), 1.0)            # cm/s
        thr_b = max(v_frac * abs(v[pb]), 1.0)
        start = _edge(v, pa, a, thr_a)
        far_in = _edge(v, pa, i_far, thr_a)
        far_out = _edge(v, pb, i_far, thr_b)
        end = _edge(v, pb, b, thr_b)
        if far_out < far_in:
            far_in = far_out = i_far
        amp = s[i_far] - min(s[start], s[end])
        if amp < min_rom or (end - start) / fps < min_dur_s:
            continue
        reps.append(Rep(index=len(reps) + 1, start=int(start), far_in=int(far_in), far=int(i_far),
                        far_out=int(far_out), end=int(end), rest_before=int(a), rest_after=int(b)))
    return reps


def phase_at(reps: list[Rep], i: int) -> tuple[int | None, str]:
    """Which rep (1-based) and phase ("pre", "away", "hold", "back", "rest") frame i is in."""
    for r in reps:
        if r.pre <= i < r.start:
            return r.index, "pre"
        if r.start <= i < r.far_in:
            return r.index, "away"
        if r.far_in <= i <= r.far_out:
            return r.index, "hold"
        if r.far_out < i <= r.end:
            return r.index, "back"
    done = [r.index for r in reps if r.end < i]
    return (done[-1] if done else None), "rest"
