import numpy as np
import pytest

from formcoach.analyze import analyze
from formcoach.body import angle, angle_from_vertical
from formcoach.reps import segment_reps, zigzag
from formcoach.signal import medfilt, savgol

from synth import H_CM, PX_PER_CM, bench_track


def status(a, rep, check_id):
    return next(c for c in a.rep_checks[rep] if c.id == check_id)


# ---------------------------------------------------------------- building blocks

def test_angle_and_vertical():
    assert angle(np.array([1, 0]), np.array([0, 0]), np.array([0, 1])) == pytest.approx(90)
    assert angle(np.array([-1, 0]), np.array([0, 0]), np.array([1, 0])) == pytest.approx(180)
    assert angle_from_vertical(np.array([0, 10]), np.array([0, 0])) == pytest.approx(0)
    assert angle_from_vertical(np.array([10, 10]), np.array([0, 0])) == pytest.approx(45)


def test_savgol_derivative_of_quadratic_is_exact():
    t = np.arange(100) / 30.0
    y = 3 * t ** 2 + 2 * t
    dy = savgol(y, 7, 2, deriv=1, dt=1 / 30.0)
    assert np.allclose(dy[5:-5], 6 * t[5:-5] + 2, atol=1e-6)


def test_medfilt_removes_single_frame_spike():
    y = np.linspace(0, 10, 50)
    y[20] = 500
    assert abs(medfilt(y, 5)[20] - 10 * 20 / 49) < 0.5


def test_zigzag_and_reps_on_noisy_sine():
    fps = 30
    t = np.arange(0, 12, 1 / fps)
    sig = 20 * np.cos(2 * np.pi * t / 3) + np.random.default_rng(1).normal(0, 0.8, t.size)  # starts high
    reps = segment_reps(sig, fps, rest="high", min_rom=5)
    assert len(reps) == 4
    assert [p[1] for p in zigzag(-sig, 10)][:3] == ["min", "max", "min"]


def test_incomplete_last_rep_is_dropped():
    fps = 30
    t = np.arange(0, 7.6, 1 / fps)            # ends at the bottom of the 3rd rep
    sig = 20 * np.cos(2 * np.pi * t / 3)
    assert len(segment_reps(sig, fps, rest="high", min_rom=5)) == 2


# ---------------------------------------------------------------- whole pipeline

def test_bench_clean_set_numbers():
    a = analyze(bench_track(), "bench", height_cm=H_CM, lang="en")
    assert a.body.view == "side"
    assert a.body.calib.cm_per_px == pytest.approx(1 / PX_PER_CM, rel=0.03)
    assert len(a.reps) == 3
    for m in a.rep_metrics:
        assert m["t_ecc"] == pytest.approx(1.2, abs=0.2)
    assert a.rep_metrics[0]["t_con"] == pytest.approx(0.9, abs=0.2)
    assert a.rep_metrics[2]["t_con"] == pytest.approx(1.3, abs=0.2)
    # slower last rep -> velocity loss ~ 1 - 0.9/1.3 = 31 %
    assert a.report["set"]["velocity_loss_pct"] == pytest.approx(31, abs=6)
    for k in range(3):
        for cid in ("touch_point", "depth", "lockout", "finish", "forearms", "bar_path", "hips", "eccentric"):
            assert status(a, k, cid).status == "ok", (k, cid, status(a, k, cid))
    assert status(a, 2, "bar_speed").status in ("warn", "fail")
    assert a.report["set"]["grade"] in ("A", "B")


def test_bench_faults_are_flagged():
    a = analyze(bench_track(reps=((0.4, 0.0, 0.9),) * 3, touch_frac=0.04, top_gap=6.0, hip_lift_cm=8.0),
                "bench", height_cm=H_CM, lang="uk")
    assert len(a.reps) == 3
    for k in range(3):
        assert status(a, k, "touch_point").status == "fail"     # too high on the chest
        assert status(a, k, "lockout").status in ("warn", "fail")
        assert status(a, k, "eccentric").status == "fail"       # 0.4 s drop
        assert status(a, k, "hips").status == "fail"
    pr = [p["id"] for p in a.report["priorities"]]
    assert pr[0] == "touch_point"                              # most important check first
    assert {"touch_point", "eccentric", "hips"} <= set(pr)
    assert all(p["cue"] for p in a.report["priorities"] if p["severity"] > 0)
    assert a.report["lang"] == "uk"


def test_height_scales_centimetres():
    a1 = analyze(bench_track(), "bench", height_cm=180, lang="en")
    a2 = analyze(bench_track(), "bench", height_cm=160, lang="en")
    assert a2.rep_metrics[0]["rom_cm"] == pytest.approx(a1.rep_metrics[0]["rom_cm"] * 160 / 180, rel=0.01)


def test_noise_robustness():
    a = analyze(bench_track(noise_px=2.0), "bench", height_cm=H_CM, lang="en")
    assert len(a.reps) == 3
    assert a.body.calib.cm_per_px == pytest.approx(1 / PX_PER_CM, rel=0.06)
