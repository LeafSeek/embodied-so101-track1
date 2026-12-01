"""Run a reproducible closed-loop simulation evaluation, logging every seed."""

import argparse
import importlib
import json
from pathlib import Path

from .env import Bench
from .policy import PROMPTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=PROMPTS, required=True)
    p.add_argument(
        "--policy", default="hold", help="hold or module:function(env, observation)"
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
    for seed in range(args.seed, args.seed + args.episodes):
        obs, _ = env.reset(seed=seed)
        target = obs[env.addr].copy()
        while True:
            action = policy(env, obs) if policy else target
            obs, _, success, timeout, _ = env.step(action)
            if success or timeout:
                break
        rows.append({"seed": seed, "steps": env.steps, "success": bool(success)})
    result = {
        "task": args.task,
        "policy": args.policy,
        "episodes": rows,
        "successes": sum(r["success"] for r in rows),
        "n": len(rows),
    }
    payload = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
