"""Offline Track 1 baseline. Outputs stay in the demonstration's native units."""

from pathlib import Path

import numpy as np
from PIL import Image

PROMPTS = {
    "lift": "lift up the red cube",
    "stack": "stack the red cube on the green cube",
    "sort": "sort the cubes by color",
}


def front_features(image):
    small = Image.fromarray(image).resize((8, 6), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float64).ravel() / 255


class Policy:
    def __init__(self, checkpoint_dir=Path("checkpoints")):
        self.heads = {}
        for task, prompt in PROMPTS.items():
            path = Path(checkpoint_dir) / f"{task}.npz"
            if path.is_file():
                with np.load(path) as checkpoint:
                    self.heads[prompt] = dict(checkpoint)

    def get_action(self, observation):
        head = self.heads[observation["prompt"]]
        states = observation["state"]
        if head["bias"].size == 12:
            if "arm" in states:
                state = np.asarray(states["arm"])
            else:
                state = np.concatenate([states["left_arm"], states["right_arm"]])
        else:
            state = np.asarray(states["right_arm"])
        if state.shape != head["bias"].shape or not np.isfinite(state).all():
            raise ValueError("Expected complete joint state in dataset order and units")
        features = np.r_[state, front_features(observation["images"]["front"])]
        delta = (features - head["mean"]) / head["scale"] @ head["weights"] + head[
            "bias"
        ]
        return (state + delta).astype("float32")[None, :]

    get_actions = get_action
