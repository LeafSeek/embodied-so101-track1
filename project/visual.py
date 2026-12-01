"""Common visual-policy interface for course observations and local physics rollouts."""

from time import perf_counter

import numpy as np

from .cameras import Views
from .joints import JointMap, course_state
from .policy import PROMPTS, rgb_image


class BoundedPolicy:
    """Accept recorded-unit observations and return bounded recorded-unit chunks."""

    def __init__(self, task, model, policy):
        self.prompt = PROMPTS[task]
        self.joints = JointMap(task, model)
        self.policy = policy
        available = (
            ("front", "left_wrist", "right_wrist")
            if task == "sort"
            else ("front", "wrist")
        )
        self.image_keys = tuple(getattr(policy, "image_keys", available))
        if not set(self.image_keys) <= set(available):
            raise ValueError(f"Expected {task} cameras from {available}")

    def get_action(self, observation):
        if observation["prompt"] != self.prompt:
            raise ValueError(f"Expected task prompt {self.prompt!r}")
        course_state(observation["state"], len(self.joints.names))
        for key in self.image_keys:
            rgb_image(observation["images"][key], key)
        return self.joints.bounded_chunk(self.policy.get_action(observation)).astype(
            "float32"
        )

    get_actions = get_action


class VisualRollout:
    def __init__(self, env, policy):
        self.env = env
        self.bounded = BoundedPolicy(env.task, env.model, policy)
        self.views = Views(env.model, env.task)
        self.actions = iter(())
        self.inference_ms = []

    def reset(self):
        self.actions = iter(())
        reset = getattr(self.bounded.policy, "reset", None)
        if reset:
            reset()

    def observation(self):
        q = self.bounded.joints.to_native(self.env.data.qpos[self.env.addr]).astype(
            "float32"
        )
        state = {"arm": q} if self.env.task == "sort" else {"right_arm": q}
        return {
            "prompt": self.bounded.prompt,
            "state": state,
            "images": {
                key: self.views.frame(self.env.data, key)
                for key in self.bounded.image_keys
            },
        }

    def step_target(self):
        target = next(self.actions, None)
        if target is None:
            observation = self.observation()
            start = perf_counter()
            self.actions = iter(self.bounded.get_action(observation))
            self.inference_ms.append((perf_counter() - start) * 1000)
            target = next(self.actions)
        joints = self.bounded.joints
        return joints.to_radians(target).clip(joints.low, joints.high)

    def timing(self):
        return {
            "calls": len(self.inference_ms),
            "median_ms": float(np.median(self.inference_ms)),
            "p95_ms": float(np.percentile(self.inference_ms, 95)),
        }

    def close(self):
        self.views.close()
