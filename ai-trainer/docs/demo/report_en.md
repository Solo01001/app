# Technique analysis: Push press

`synthetic push press (3 reps)` · 12.9 s · Filmed from the side, 3 reps in one set.

_Works the front and side delts, triceps, upper traps and serratus, with the legs driving and the core holding the torso still._

**3** reps analysed, every frame · **89** average score out of 100 (90, 89, 88) · **Push press** — recognised variant · **1 + 2** to fix: 1 error, 2 borderline · **0.73 m/s** average speed up; peak drops 18% by rep 3

**Verdict:** Good technique with a few things to tidy up. What passes: wrist stacked over the shoulder, vertical path; finishes over the middle of the foot; neutral spine, ribs down, no extra arch. The main error shows up in every rep: lowering time (1.0 s, 0.8 s, 0.8 s; 1.5-2 s). Borderline: torso vertical in the dip (5° shift, 2° shift, 4° shift); elbow lockout (167°, 168°, 167°).

### Push press

Before every press the knees bend to 129-132° and the bar leaves the shoulders as the legs straighten. A strict press keeps the knees above 170°. The dip is judged for quality instead of being flagged as cheating.

## Next session: 3 things

1. **Lower slower: 1.5-2 s.** Lowering time: now 1.0 s, 0.8 s, 0.8 s, aim 1.5-2 s. Lowering is too fast. Take 1.5-2 s on the way down and stay tight.
2. **Finish the lockout: biceps to the ears.** Elbow lockout: now 167°, 168°, 167°, aim ≥ 168°. The elbows stop just short of straight. Press until the biceps reach the ears.
3. **Dip straight down, keep the torso upright.** Torso vertical in the dip: now 5° shift, 2° shift, 4° shift, aim < 4.5°. Torso tips in the dip. Dip straight down: torso upright, knees forward, heels down.

## What each rep showed

| Check | Rep 1 | Rep 2 | Rep 3 | Conclusion |
|---|---|---|---|---|
| Torso vertical in the dip | 5° shift | 2° shift | 4° shift | 🟠 borderline, rep 1 (5° shift), reps 2 and 3 held; aim for < 4.5° |
| Dip depth, knee | 131° | 132° | 129° | 🟣 variant, the same push-press dip every rep |
| Elbow lockout | 167° | 168° | 167° | 🟠 borderline, every rep; aim for ≥ 168° |
| Arm vertical at the top | +2° | +4° | +1° | 🟢 on target, wrist stacked over the shoulder, vertical path |
| Bar over midfoot at the top | -5 cm | -2 cm | -6 cm | 🟢 on target, finishes over the middle of the foot |
| Low back arch at the top | -4 mm | -3 mm | +1 mm | 🟢 on target, neutral spine, ribs down, no extra arch |
| Lean-back at the top | 4° | 3° | 4° | 🟢 on target, no lean-back, under 7° |
| Forearm vertical in the rack | -2° | +6° | +4° | 🟢 on target, vertical, within 10° |
| Lowering time | 1.0 s | 0.8 s | 0.8 s | 🔴 fix, every rep; aim for 1.5-2 s |
| Peak speed up | 1.15 m/s | 0.94 m/s | 0.94 m/s | ⚪ note, drops 18% by rep 3, early fatigue |

## What works

| Element | Result | Norm |
|---|---|---|
| Dip depth, knee | 129° to 132° | 🟣 120-150° for a push press (strict: knees > 170°) |
| Arm vertical at the top | +1° to +4° | 🟢 wrist stacked over the shoulder, vertical path |
| Bar over midfoot at the top | -6 to -2 cm | 🟢 finishes over the middle of the foot |
| Low back arch at the top | -4 to +1 mm | 🟢 neutral spine, ribs down, no extra arch |
| Lean-back at the top | 3° to 4° | 🟢 no lean-back, under 7° |
| Forearm vertical in the rack | -2° to +6° | 🟢 vertical, within 10° |

## Rep numbers

| | Rep 1 | Rep 2 | Rep 3 |
|---|---|---|---|
| Dip depth, knee | 131° | 132° | 129° |
| Press time | 0.9 s | 1.1 s | 1.1 s |
| Peak speed | 1.15 m/s | 0.94 m/s | 0.94 m/s |
| Avg speed up | 0.83 m/s | 0.67 m/s | 0.68 m/s |
| Hold at the top | 0.3 s | 0.3 s | 0.3 s |
| Lowering time | 1.0 s | 0.8 s | 0.8 s |
| Score | 90 | 89 | 88 |

## How it was measured

- MediaPipe Pose Landmarker (heavy) found the body in 387 of 387 frames: 33 points per frame plus a body mask.
- The body mask gives the outline of the back, so the low-back curve is measured in every frame against the start position.
- Each check has a rule: on target, borderline or fix (scored), or variant / note (measured, not scored). A rep's score is the average of its scored checks.
- Centimetres are scaled from the body in the frame (segment lengths as a share of 178 cm); speed comes from the bar's movement and the real frame times.
- One 2-D camera: roughly ±3-5° on angles and ±5-10% on cm and m/s; motion toward the camera is not visible.
- 1 px = 0.250 cm (upper_arm, forearm, thigh, shank, trunk)

_Camera exactly side-on at chest height; feet, bar and lockout must stay in frame._
