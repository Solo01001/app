"""Command line.

    formcoach analyze VIDEO -e press --height 180   one set -> annotated video + report
    formcoach demo                                  the original's push-press set, synthetic, no camera needed
    formcoach exercises                             list exercises and checks
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .exercises import EXERCISES
from .exercises.base import STATUS_LABEL, tr


def _outputs(a, video, out: Path, args, t0: float, video_name: str) -> int:
    from .render import render_card, render_keyframes, render_video
    from .report import write_charts, write_json, write_markdown
    from .report_html import write_html

    files = {"report_json": write_json(a, out / "report.json"),
             "report_md": write_markdown(a, out / "report.md", video_name),
             "charts": write_charts(a, out / "charts.png"),
             "card": render_card(a, str(out / "card.png"))}
    keyframes = render_keyframes(a, video() if callable(video) else video, str(out / "keyframes"),
                                 max_side=args.max_side)
    coach_md = None
    if args.coach:
        from .coach import coach
        print("[formcoach] asking Claude for coaching…", file=sys.stderr)
        coach_md = coach(a.report, keyframes, lang=args.lang, effort=args.effort)
        (out / "coach.md").write_text(coach_md + "\n", encoding="utf-8")
        files["coach"] = str(out / "coach.md")
    files["report_html"] = write_html(a, out / "report.html", coach_md, files["charts"])
    if not args.no_video:
        files["video"] = render_video(a, video() if callable(video) else video, str(out / "annotated.mp4"),
                                      max_side=args.max_side, out_h=args.out_h)

    st, lang = a.report["set"], args.lang
    uk = lang == "uk"
    print(f"\n{a.name}: {st['reps']} {'повт.' if uk else 'reps'}, "
          f"{'бал' if uk else 'score'} {st['score']}/100 {st['rep_scores']}"
          + (f", {'пік падає на' if uk else 'peak drops'} {st['peak_drop_pct']:.0f}%" if st.get("peak_drop_pct") is not None else ""))
    for row in a.rows:
        label = tr(STATUS_LABEL[row["overall"]], lang)
        print(f"  {label:11s} {row['name']:32s} {' | '.join(row['shorts'])}")
    for w in a.report["warnings"]:
        print(f"  ! {w}")
    if coach_md:
        print("\n" + coach_md)
    print(f"\nfiles ({time.time() - t0:.0f}s):")
    for k, v in files.items():
        print(f"  {k:12s} {v}")
    print(f"  {'keyframes':12s} {out / 'keyframes'} ({len(keyframes)})")
    return 0


def _analyze(args: argparse.Namespace) -> int:
    from .analyze import analyze
    from .pose import PoseTrack, track_video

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
    return _outputs(a, str(video), out, args, t0, video.name)


def _demo(args: argparse.Namespace) -> int:
    from .analyze import analyze
    from .synth import push_press

    out = Path(args.out or Path("runs") / f"demo_push_press_{args.lang}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    track, frames = push_press(height_cm=args.height or 178.0)
    a = analyze(track, "press", height_cm=args.height or 178.0, lang=args.lang)
    args.max_side = None
    return _outputs(a, lambda: iter(frames), out, args, t0, "synthetic push press (3 reps)")


def _exercises(args: argparse.Namespace) -> int:
    lang = args.lang
    for ex in EXERCISES.values():
        print(f"{ex.key:9s} {tr(ex.name, lang)}  [{ex.view} view]  {tr(ex.setup_tip, lang)}")
        for c in ex.checks:
            print(f"           - {tr(c.name, lang)} [{'/'.join(c.views)}]: {tr(c.target, lang)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="formcoach", description="AI personal trainer that grades every rep.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--height", type=float, default=None, help="lifter height in cm (sets the cm scale)")
        sp.add_argument("--lang", choices=["uk", "en"], default="uk")
        sp.add_argument("-o", "--out", default=None, help="output folder")
        sp.add_argument("--no-video", action="store_true", help="skip rendering the annotated video")
        sp.add_argument("--out-h", type=int, default=960, help="height of the rendered video (px)")
        sp.add_argument("--coach", action="store_true", help="ask Claude to write coaching from the report")
        sp.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")

    a = sub.add_parser("analyze", help="analyse one set from a video")
    a.add_argument("video")
    a.add_argument("-e", "--exercise", required=True, help=f"one of: {', '.join(EXERCISES)} (ohp/push_press = press)")
    common(a)
    a.add_argument("--view", choices=["side", "front"], default=None, help="override camera view detection")
    a.add_argument("--max-side", type=int, default=960, help="downscale frames for tracking (px)")
    a.add_argument("--model", default=None, help="path to a pose_landmarker .task file")
    a.add_argument("--model-variant", choices=["heavy", "full", "lite"], default="heavy")
    a.add_argument("--no-mask", action="store_true", help="skip the segmentation mask")
    a.add_argument("--retrack", action="store_true", help="ignore the cached pose.npz")
    a.set_defaults(fn=_analyze)

    d = sub.add_parser("demo", help="run the whole pipeline on a synthetic replay of the original push-press set")
    common(d)
    d.set_defaults(fn=_demo)

    e = sub.add_parser("exercises", help="list supported exercises and their checks")
    e.add_argument("--lang", choices=["uk", "en"], default="uk")
    e.set_defaults(fn=_exercises)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
