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
        for cid in ("touch_point", "depth", "lockout", "finish", "forearms", "bar_path", "hips", "lowering"):
            assert status(a, k, cid).status == "ok", (k, cid, status(a, k, cid))
    assert status(a, 2, "speed").status == "note"              # measured, not scored
    assert status(a, 2, "speed").score is None
    assert a.report["set"]["score"] >= 95
    assert a.report["set"]["peak_drop_pct"] == pytest.approx(31, abs=6)


def test_bench_faults_are_flagged():
    a = analyze(bench_track(reps=((0.4, 0.0, 0.9),) * 3, touch_frac=0.04, top_gap=6.0, hip_lift_cm=8.0),
                "bench", height_cm=H_CM, lang="uk")
    assert len(a.reps) == 3
    for k in range(3):
        assert status(a, k, "touch_point").status == "fail"     # too high on the chest
        assert status(a, k, "lockout").status in ("warn", "fail")
        assert status(a, k, "lowering").status == "fail"        # 0.4 s drop
        assert status(a, k, "hips").status == "fail"
    pr = [p["id"] for p in a.report["priorities"]]
    assert pr[0] == "touch_point"                              # most important check first
    assert {"touch_point", "lowering", "hips"} <= set(pr)
    assert all(m["score"] < 75 for m in a.rep_metrics)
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


# ---------------------------------------------------------------- the original demo, replayed

def test_push_press_replay_matches_the_original_analysis():
    """Synthetic replay of the original set: the verdicts must match the original's table."""
    from formcoach.report import markdown
    from formcoach.report_html import render_html
    from formcoach.synth import push_press

    track, _ = push_press(render=False)
    a = analyze(track, "press", height_cm=178, lang="en")
    assert a.variant["key"] == "push_press"                       # recognised on its own
    assert len(a.reps) == 3 and a.body.view == "side"
    rows = {r["id"]: r for r in a.rows}
    assert rows["torso_dip"]["statuses"] == ["warn", "ok", "ok"]  # rep 1 tipped 5°, reps 2 and 3 held
    assert rows["dip_depth"]["overall"] == "variant"              # 120-150°, not scored
    assert all(120 <= m["dip_knee"] <= 150 for m in a.rep_metrics)
    assert rows["elbow_lockout"]["overall"] == "warn"             # stops just short of straight
    for cid in ("arm_vertical", "low_back", "lean_back", "rack_forearm"):
        assert rows[cid]["overall"] == "ok", cid
    assert rows["lowering"]["statuses"] == ["fail"] * 3           # 0.8-1.0 s instead of 1.5-2 s
    assert rows["speed"]["overall"] == "note"
    assert 12 <= a.report["set"]["peak_drop_pct"] <= 25           # peak speed drops by rep 3
    lb = [c.value for rc in a.rep_checks for c in rc if c.id == "low_back"]
    assert all(abs(v - e) <= 4 for v, e in zip(lb, (-6, -4, 1)))  # mm, from the body mask
    assert all(80 <= s <= 95 for s in a.report["set"]["rep_scores"])
    assert "Push press" in markdown(a) and "What each rep showed" in render_html(a)


def test_phases_and_live_values():
    from formcoach.reps import phase_at
    from formcoach.synth import push_press

    track, _ = push_press(render=False)
    a = analyze(track, "press", height_cm=178, lang="uk")
    r = a.reps[0]
    assert r.pre < r.start < r.far_in <= r.far_out < r.end
    assert phase_at(a.reps, (r.pre + r.start) // 2)[1] == "pre"    # the dip
    assert phase_at(a.reps, r.far)[1] == "hold"                    # lockout
    for key in ("elbow", "torso", "lowback", "knee"):
        assert key in a.live and len(a.live[key]) == a.body.n
    assert a.report["lang"] == "uk" and a.name == "Швунг жимовий"


def test_front_view_measures():
    from formcoach import measures as M

    class B:  # minimal stand-in for Body
        def __init__(self, P):
            self.P = P

        def j(self, joint, side=None):
            return self.P[f"{side}_{joint}"]

        def mid(self, joint):
            return 0.5 * (self.P[f"left_{joint}"] + self.P[f"right_{joint}"])

    one = lambda x, y: np.array([[x, y]], float)  # noqa: E731
    P = {"left_knee": one(-8, 50), "right_knee": one(8, 50), "left_ankle": one(-12, 8), "right_ankle": one(12, 8),
         "left_heel": one(-12, 2), "right_heel": one(12, 2), "left_foot_index": one(-14, 0),
         "right_foot_index": one(14, 0), "left_hip": one(-6, 90), "right_hip": one(12, 90),
         "left_shoulder": one(-20, 140), "right_shoulder": one(20, 143)}
    b = B(P)
    assert M.knees_vs_feet(b)[0] == pytest.approx(16 - 24)        # knees 8 cm inside the feet
    assert M.hips_off_centre(b)[0] == pytest.approx(3.0)
    assert M.shoulder_tilt(b)[0] == pytest.approx(np.degrees(np.arctan2(3, 40)))
