"""Checks that a fresh clone can simulate and infer without external assets or data."""

import argparse

import numpy as np
from gymnasium.utils.env_checker import check_env

from .env import Bench
from .policy import PROMPTS, Policy
from .visual import VisualRollout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vision",
        action="store_true",
        help="also render and run one bounded RGB policy step per task",
    )
    args = parser.parse_args()
    policy = Policy()
    for task, prompt in PROMPTS.items():
        env = Bench(task)
        check_env(env, skip_render_check=True)
        initial, _ = env.reset(seed=2026)
        assert np.array_equal(initial, env.reset(seed=2026)[0])
        assert not env.satisfies()
        target = initial[env.addr]
        for _ in range(50):
            obs, _, success, _, _ = env.step(target)
            assert np.isfinite(obs).all() and not success
        states = {"arm": np.zeros(12)} if task == "sort" else {"right_arm": np.zeros(6)}
        action = policy.get_action(
            {
                "prompt": prompt,
                "state": states,
                "images": {"front": np.zeros((480, 640, 3), np.uint8)},
            }
        )
        assert action.shape == (1, env.model.nu) and np.isfinite(action).all()
        if args.vision:
            visual = VisualRollout(env, policy)
            try:
                for key in visual.views.names:
                    frame = visual.views.frame(env.data, key)
                    assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
                    assert frame.max() > frame.min(), f"Empty {task}/{key}"
                action_rad = visual.step_target()
                assert env.action_space.contains(action_rad)
                env.step(action_rad)
                print(f"{task}: RGB {', '.join(visual.views.names)}, bounded action OK")
            finally:
                visual.close()
        print(
            f"{task}: deterministic reset, 50 steps, checkpoint output {action.shape}"
        )
    print("OK")


if __name__ == "__main__":
    main()
