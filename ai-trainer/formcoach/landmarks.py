"""MediaPipe Pose landmark indices (33 points) and skeleton connections."""

NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
]
IDX = {n: i for i, n in enumerate(NAMES)}
N_LANDMARKS = len(NAMES)

# Joints that have a left/right pair. "shoulder" -> ("left_shoulder", "right_shoulder")
PAIRED = ["ear", "shoulder", "elbow", "wrist", "pinky", "index", "thumb",
          "hip", "knee", "ankle", "heel", "foot_index"]


def side_name(side: str, joint: str) -> str:
    """side_name("left", "elbow") -> "left_elbow"."""
    return f"{side}_{joint}"


CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),          # arms + shoulders
    (15, 17), (15, 19), (17, 19), (15, 21),                    # left hand
    (16, 18), (16, 20), (18, 20), (16, 22),                    # right hand
    (11, 23), (12, 24), (23, 24),                              # torso
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),          # left leg
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),          # right leg
    (0, 7), (0, 8),                                            # head
]

# Landmarks used to decide which side of the body faces the camera.
SIDE_PROBE = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
