"""Checks that a fresh clone can simulate and infer without external assets or data."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from .env import Bench
from .policy import PROMPTS, Policy


def main():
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
        print(
            f"{task}: deterministic reset, 50 steps, checkpoint output {action.shape}"
        )
    print("OK")


if __name__ == "__main__":
    main()
