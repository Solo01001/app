"""Step 7 (optional): Claude turns the numbers into coaching.

The measurement pipeline is deterministic. Claude gets the rep-by-rep report
(JSON) plus the annotated turnaround/lockout frame of every rep and writes
what a coach would say after the set: what was good, the 1-3 fixes that matter
most with a cue and a drill, and what to do on the next set (load / reps from
the velocity loss). It is told to stay inside what was measured.

Credentials: `ant auth login` (Claude Console sign-in) or ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

MODEL = "claude-opus-5-5"

SYSTEM = """You are an experienced strength coach reviewing one set that was filmed on a phone and measured by a \
computer-vision pipeline (MediaPipe Pose, 33 landmarks per frame, single 2-D camera). You receive the rep-by-rep \
measurements as JSON and annotated still frames of each rep (skeleton, joint angles, bar path coloured by speed).

How to coach:
- Ground every statement in the numbers or the frames you were given. Quote the measured value and the target.
- Prioritise: at most three fixes, most important first (safety > range of motion > efficiency > style). \
A check that failed on every rep matters more than a one-off.
- For each fix give one short cue the lifter can think about mid-rep, and one drill or setup change.
- Say what was done well, briefly and specifically.
- Use the velocity loss and the per-rep speeds to advise the next set (keep / add / drop load, or stop the set \
earlier). Typical guide: <10-15% loss = plenty in reserve; 20-30% = productive hypertrophy/strength set; >35-40% = \
close to failure.
- Statuses: ok = on target, warn = borderline, fail = fix (these are scored 0-100); "variant" is a recognised
  variant, not an error (e.g. a knee dip that makes it a push press: judge the dip for quality); "note" is measured,
  not scored (e.g. peak speed). A rep's score is the average of its scored checks.
- Be honest about limits: one camera cannot see motion toward or away from it, and cm/m/s come from body \
proportions (about ±5-10%). If the camera angle looks wrong for a check, say so instead of trusting it.
- No medical diagnosis. If something could hurt (e.g. lumbar flexion under load, pain), recommend a qualified coach \
or clinician.
Write in {language}. Format: short Markdown with these sections: Verdict (one line with the average score), \
What went well, Fix first, Next session: 3 things, Measurement notes. Keep it under 300 words."""


def _compact(report: dict) -> dict:
    keep = {k: report[k] for k in ("exercise", "exercise_name", "variant", "set", "tracking", "priorities",
                                   "summary", "warnings")}
    keep["calibration"] = {k: report["calibration"][k] for k in ("cm_per_px", "height_cm", "height_assumed")}
    keep["reps"] = [{k: v for k, v in r.items() if k != "phases"} for r in report["reps"]]
    return keep


def _image_block(path: str) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def coach(report: dict, keyframes: list[str], lang: str = "uk", effort: str = "medium",
          max_images: int = 8) -> str:
    import anthropic

    language = "Ukrainian" if lang == "uk" else "English"
    content: list[dict] = []
    for p in keyframes[:max_images]:
        content.append({"type": "text", "text": f"Frame: {Path(p).stem}"})
        content.append(_image_block(p))
    content.append({"type": "text", "text": "Measurements (JSON):\n" +
                    json.dumps(_compact(report), ensure_ascii=False, default=float)})
    content.append({"type": "text", "text": "Review this set as my coach."})

    client = anthropic.Anthropic()
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            system=SYSTEM.format(language=language),
            messages=[{"role": "user", "content": content}],
        ) as stream:
            msg = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise SystemExit("Claude coach: no valid credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.PermissionDeniedError as e:
        raise SystemExit(f"Claude coach: permission denied ({e.message}).")
    except anthropic.RateLimitError:
        raise SystemExit("Claude coach: rate limited after retries. Try again in a minute.")
    except anthropic.BadRequestError as e:
        raise SystemExit(f"Claude coach: bad request ({e.message}).")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"Claude coach: API error {e.status_code} ({e.message}).")
    except anthropic.APIConnectionError:
        raise SystemExit("Claude coach: network error, could not reach the API.")
    except TypeError as e:   # raised by the SDK when no credentials can be resolved at all
        raise SystemExit(f"Claude coach: no credentials found ({e}). "
                         "Run `ant auth login` or set ANTHROPIC_API_KEY, then re-run with --coach.")

    if msg.stop_reason == "refusal":
        cat = getattr(getattr(msg, "stop_details", None), "category", None)
        return f"_Claude declined to review this set (category: {cat})._"
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    if msg.stop_reason == "max_tokens":
        text += "\n\n_(truncated)_"
    return text
