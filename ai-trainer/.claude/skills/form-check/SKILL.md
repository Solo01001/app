---
name: form-check
description: Grade a lifting video rep by rep (bench press, squat, deadlift, overhead press, lat pulldown) and coach the lifter. Use when the user gives a gym video and asks for a form check, technique review, rep analysis, bar speed or "what should I fix".
---

# Form check: Claude as a personal trainer

You turn one filmed set into a rep-by-rep form review, the way the original
build did: a measurement pipeline (MediaPipe Pose Heavy + NumPy + OpenCV)
does the numbers, you do the coaching.

## 1. Get the inputs

- The video path. If the user did not say which lift it is, look at one frame
  (`ffmpeg -ss 1 -i VIDEO -frames:v 1 /tmp/frame.jpg`, then read the image) and
  decide: `bench`, `squat`, `deadlift`, `ohp` or `pulldown`.
- The lifter's height in cm, if they gave it (sets the cm scale). Otherwise run
  without it and say the scale assumes 175 cm.
- Language: answer in the user's language; pass `--lang uk` for Ukrainian, `--lang en` otherwise.

## 2. Run the pipeline

```bash
python -m formcoach analyze "VIDEO" -e EXERCISE [--height CM] --lang uk -o runs/NAME
```

Run it from the project root (`pip install -e .` once if `formcoach` is not
importable). The first run downloads the pose model (~30 MB). Output folder:

- `report.json`: every rep, every check (status ok / warn / fail / info / na, measured value, target, cue)
- `report.md`: the same as a readable report
- `keyframes/*.jpg`: annotated turnaround and lockout frame of every rep
- `charts.png`: bar height, bar speed, per-rep velocity
- `annotated.mp4`: the video with skeleton, angles, bar path and the live checklist

## 3. Read before you coach

Read `report.json`, look at every keyframe image and at `charts.png`. Check the
`warnings` array first: wrong camera view, low tracking coverage or no reps
found mean you should ask for a better video before coaching.

## 4. Coach

Write a short review:

1. **Verdict**: lift, reps, set grade, velocity loss.
2. **What went well**: specific, with numbers.
3. **Fix first**: at most three items from `priorities`, most important first.
   For each: the measured value vs. the target, which reps, one cue to think
   about mid-rep, one drill or setup change. A check that failed on every rep
   outranks a one-off. `info` items are classifications (e.g. push press), not errors.
4. **Next set**: from velocity loss (<15% = lots in reserve, 20-30% = solid
   working set, >35% = close to failure) say whether to keep, add or drop load.
5. **Measurement notes**: one camera sees only the image plane; cm and m/s come
   from body proportions (about ±5-10%); angles about ±3-5°. If a frame shows a
   tracking error (skeleton off the body), discount that check and say so.

Stay inside what was measured. No medical diagnosis; for pain or a suspected
injury, refer to a qualified coach or clinician.

Point the user to `annotated.mp4` and `report.md` at the end.
