"""Command line: `formcoach analyze VIDEO --exercise bench` -> annotated video + report."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .exercises import EXERCISES
from .exercises.base import tr


def _analyze(args: argparse.Namespace) -> int:
    from .analyze import analyze
    from .pose import PoseTrack, track_video
    from .render import render_keyframes, render_video
    from .report import write_charts, write_json, write_markdown

    video = Path(args.video)
    if not video.exists():
        print(f"no such file: {video}", file=sys.stderr)
        return 2
    out = Path(args.out or Path("runs") / f"{video.stem.replace(' ', '_')}_{args.exercise}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pose_cache = out / "pose.npz"
    if pose_cache.exists() and not args.retrack:
        track = PoseTrack.load(pose_cache)
        print(f"[formcoach] reusing {pose_cache}", file=sys.stderr)
    else:
        track = track_video(str(video), model_path=args.model, variant=args.model_variant,
                            max_side=args.max_side, with_masks=not args.no_mask)
        track.save(pose_cache)

    try:
        a = analyze(track, args.exercise, height_cm=args.height, lang=args.lang, view=args.view)
    except (ValueError, KeyError) as e:
        print(f"[formcoach] {e}", file=sys.stderr)
        return 1
    files = {
        "report_json": write_json(a, out / "report.json"),
        "report_md": write_markdown(a, out / "report.md", video.name),
        "charts": write_charts(a, out / "charts.png"),
    }
    keyframes = render_keyframes(a, str(video), str(out / "keyframes"), max_side=args.max_side)
    if not args.no_video:
        files["video"] = render_video(a, str(video), str(out / "annotated.mp4"), max_side=args.max_side)
    if args.coach:
        from .coach import coach
        print("[formcoach] asking Claude for coaching…", file=sys.stderr)
        text = coach(a.report, keyframes, lang=args.lang, effort=args.effort)
        (out / "coach.md").write_text(text + "\n", encoding="utf-8")
        files["coach"] = str(out / "coach.md")

    st = a.report["set"]
    L = {"reps": "повт.", "grade": "оцінка", "loss": "втрата швидкості", "rep": "повт.", "ms": "м/с",
         "ecc": "негатив", "s": "с", "clean": "без зауважень"} if args.lang == "uk" else \
        {"reps": "reps", "grade": "grade", "loss": "velocity loss", "rep": "rep", "ms": "m/s",
         "ecc": "ecc", "s": "s", "clean": "clean"}
    print(f"\n{a.report['exercise_name']}: {st['reps']} {L['reps']}, {L['grade']} {st['grade']}"
          + (f", {L['loss']} {st['velocity_loss_pct']:.0f}%" if st["velocity_loss_pct"] is not None else ""))
    for m in a.rep_metrics:
        bad = [c for c in a.rep_checks[m["rep"] - 1] if c.status in ("fail", "warn")]
        print(f"  {L['rep']} {m['rep']}: {m['grade']}  {m['mcv']:.2f} {L['ms']}  {L['ecc']} {m['t_ecc']:.1f}{L['s']}  "
              + ("; ".join(f"{c.name}: {c.detail}" for c in bad) or L["clean"]))
    for w in a.report["warnings"]:
        print(f"  ! {w}")
    if args.coach:
        print("\n" + (out / "coach.md").read_text(encoding="utf-8"))
    print(f"\nfiles ({time.time() - t0:.0f}s):")
    for k, v in files.items():
        print(f"  {k:12s} {v}")
    print(f"  {'keyframes':12s} {out / 'keyframes'} ({len(keyframes)})")
    return 0


def _exercises(args: argparse.Namespace) -> int:
    lang = args.lang
    for ex in EXERCISES.values():
        print(f"{ex.key:9s} {tr(ex.name, lang)}  [{ex.view} view]  {tr(ex.setup_tip, lang)}")
        for c in ex.checks:
            print(f"           - {tr(c.name, lang)}: {tr(c.target, lang)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="formcoach", description="AI personal trainer that grades every rep.")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyse one set from a video")
    a.add_argument("video")
    a.add_argument("-e", "--exercise", required=True, help=f"one of: {', '.join(EXERCISES)}")
    a.add_argument("--height", type=float, default=None, help="lifter height in cm (sets the cm scale)")
    a.add_argument("--lang", choices=["uk", "en"], default="uk")
    a.add_argument("-o", "--out", default=None, help="output folder (default runs/<video>_<exercise>)")
    a.add_argument("--view", choices=["side", "front"], default=None, help="override camera view detection")
    a.add_argument("--max-side", type=int, default=960, help="downscale frames for tracking (px)")
    a.add_argument("--model", default=None, help="path to a pose_landmarker .task file")
    a.add_argument("--model-variant", choices=["heavy", "full", "lite"], default="heavy")
    a.add_argument("--no-mask", action="store_true", help="skip the segmentation mask")
    a.add_argument("--no-video", action="store_true", help="skip rendering the annotated video")
    a.add_argument("--retrack", action="store_true", help="ignore the cached pose.npz")
    a.add_argument("--coach", action="store_true", help="ask Claude to write coaching from the report")
    a.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")
    a.set_defaults(fn=_analyze)

    e = sub.add_parser("exercises", help="list supported exercises and their checks")
    e.add_argument("--lang", choices=["uk", "en"], default="uk")
    e.set_defaults(fn=_exercises)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
