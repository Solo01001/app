from .base import Exercise
from .bench import BENCH
from .deadlift import DEADLIFT
from .ohp import OHP
from .pulldown import PULLDOWN
from .squat import SQUAT

EXERCISES: dict[str, Exercise] = {e.key: e for e in (BENCH, SQUAT, DEADLIFT, OHP, PULLDOWN)}
ALIASES = {"press": "ohp", "overhead": "ohp", "shoulder_press": "ohp", "bench_press": "bench",
           "lat_pulldown": "pulldown", "dl": "deadlift"}


def get_exercise(key: str) -> Exercise:
    k = key.lower().replace("-", "_").replace(" ", "_")
    k = ALIASES.get(k, k)
    if k not in EXERCISES:
        raise KeyError(f"unknown exercise '{key}'. Choose from: {', '.join(EXERCISES)}")
    return EXERCISES[k]
