"""Offline Track 1 baseline. Outputs stay in the demonstration's native units."""

from pathlib import Path

import numpy as np
from PIL import Image

from .joints import course_state

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
PROMPTS = {
    "lift": "lift up the red cube",
    "stack": "stack the red cube on the green cube",
    "sort": "sort the cubes by color",
}


def rgb_image(value, key):
    image = np.asarray(value)
    if image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError(f"Expected {key} RGB uint8 (480, 640, 3)")
    return image


def front_features(image):
    small = Image.fromarray(image).resize((8, 6), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float64).ravel() / 255


class Policy:
    image_keys = ("front",)

    def __init__(self, checkpoint_dir=CHECKPOINTS):
        self.heads = {}
        for task, prompt in PROMPTS.items():
            path = Path(checkpoint_dir) / f"{task}.npz"
            if path.is_file():
                with np.load(path) as checkpoint:
                    self.heads[prompt] = dict(checkpoint)

    def get_action(self, observation):
        head = self.heads[observation["prompt"]]
        state = course_state(observation["state"], head["bias"].size)
        front = rgb_image(observation["images"]["front"], "front")
        features = np.r_[state, front_features(front)]
        delta = (features - head["mean"]) / head["scale"] @ head["weights"] + head[
            "bias"
        ]
        return (state + delta).astype("float32")[None, :]

    get_actions = get_action
