from .base import Exercise
from .bench import BENCH
from .deadlift import DEADLIFT
from .press import PRESS
from .pulldown import PULLDOWN
from .squat import SQUAT

EXERCISES: dict[str, Exercise] = {e.key: e for e in (PRESS, BENCH, SQUAT, DEADLIFT, PULLDOWN)}
ALIASES = {"ohp": "press", "push_press": "press", "pushpress": "press", "overhead": "press",
           "overhead_press": "press", "strict_press": "press", "shoulder_press": "press",
           "bench_press": "bench", "lat_pulldown": "pulldown", "dl": "deadlift"}


def get_exercise(key: str) -> Exercise:
    k = key.lower().replace("-", "_").replace(" ", "_")
    k = ALIASES.get(k, k)
    if k not in EXERCISES:
        raise KeyError(f"unknown exercise '{key}'. Choose from: {', '.join(EXERCISES)}")
    return EXERCISES[k]
