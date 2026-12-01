"""Run a reproducible closed-loop simulation evaluation, logging every seed."""

import argparse
import importlib
import json
from contextlib import ExitStack
from pathlib import Path

from .env import Bench
from .policy import PROMPTS, Policy
from .visual import VisualRollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=PROMPTS, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--policy", default="hold", help="hold or module:function(env, observation)"
    )
    group.add_argument(
        "--visual-policy",
        metavar="ridge|module:factory",
        help="course policy with get_action(observation); optional image_keys and reset()",
    )
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.episodes <= 0:
        p.error("--episodes must be positive")
    policy = None
    if args.policy != "hold":
        module, function = args.policy.split(":")
        policy = getattr(importlib.import_module(module), function)
    env = Bench(args.task)
    rows = []
    with ExitStack() as resources:
        visual = None
        if args.visual_policy:
            if args.visual_policy == "ridge":
                factory = Policy
            else:
                module, name = args.visual_policy.split(":")
                factory = getattr(importlib.import_module(module), name)
            visual = VisualRollout(env, factory())
            resources.callback(visual.close)
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            target = obs[env.addr].copy()
            if visual:
                visual.reset()
            while True:
                if visual:
                    action = visual.step_target()
                else:
                    action = policy(env, obs) if policy else target
                obs, _, success, timeout, _ = env.step(action)
                if success or timeout:
                    break
            rows.append({"seed": seed, "steps": env.steps, "success": bool(success)})
    result = {
        "task": args.task,
        "policy": args.visual_policy or args.policy,
        "episodes": rows,
        "successes": sum(r["success"] for r in rows),
        "n": len(rows),
    }
    if args.visual_policy:
        result["policy_inference"] = visual.timing()
        result["interface"] = "rgb_prompt_proprio"
        result["joint_profile"] = "course-follower-sim-2048"
    payload = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
