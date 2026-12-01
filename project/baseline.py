"""Fit per-prompt ridge regression and evaluate held-out demonstration frames."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from .policy import PROMPTS, front_features

SEED = 2026
STRIDE = 10
RIDGE = 10.0


def read_samples(root):
    # Use episode metadata for video offsets. Video and parquet shards can differ.
    episodes = {}
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for ep in pq.read_table(path).to_pylist():
            episodes[ep["episode_index"]] = ep
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    requests = defaultdict(dict)
    states, actions, ids = [], [], []
    camera = "videos/observation.images.front"
    for path in sorted((root / "data").rglob("*.parquet")):
        cols = ["episode_index", "frame_index", "observation.state", "action"]
        for row in pq.read_table(path, columns=cols).to_pylist():
            frame = row["frame_index"]
            if frame % STRIDE:
                continue
            eid = row["episode_index"]
            ep = episodes[eid]
            start = round(ep[f"{camera}/from_timestamp"] * fps)
            chunk, shard = ep[f"{camera}/chunk_index"], ep[f"{camera}/file_index"]
            video = root / camera / f"chunk-{chunk:03}/file-{shard:03}.mp4"
            if start + frame in requests[video]:
                raise ValueError(f"Duplicate video timestamp for episode {eid}")
            requests[video][start + frame] = len(ids)
            ids.append(eid)
            states.append(row["observation.state"])
            actions.append(row["action"])
    rgb = np.full((len(ids), 144), np.nan)
    for video, mapping in requests.items():
        with av.open(str(video)) as clip:
            for frame in clip.decode(video=0):
                index = round(frame.pts * frame.time_base * fps)
                if index in mapping:
                    rgb[mapping[index]] = front_features(
                        frame.to_ndarray(format="rgb24")
                    )
    if not np.isfinite(rgb).all():
        raise ValueError(f"Missing aligned RGB frames for {root}")
    return np.asarray(states), np.asarray(actions), np.asarray(ids), rgb


def fit(features, target):
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(1e-6)
    inputs = (features - mean) / scale
    bias = target.mean(axis=0)
    gram = inputs.T @ inputs + RIDGE * np.eye(inputs.shape[1])
    weights = np.linalg.solve(gram, inputs.T @ (target - bias))
    return {"mean": mean, "scale": scale, "bias": bias, "weights": weights}


def evaluate(task, data, out):
    q, action, eid, rgb = read_samples(data / task)
    episode_ids = np.unique(eid)
    shuffled = np.random.default_rng(SEED).permutation(episode_ids)
    test_ids = sorted(shuffled[: len(shuffled) // 5].tolist())
    test = np.isin(eid, test_ids)
    residual = action - q

    # Macro-average episode MAE so long trajectories cannot dominate a task.
    def error(prediction):
        per_frame = np.abs(prediction - action[test]).mean(axis=1)
        return float(np.mean([per_frame[eid[test] == i].mean() for i in test_ids]))

    metrics = {"hold": error(q[test])}
    for name, x in [("state", q), ("state_rgb", np.column_stack([q, rgb]))]:
        head = fit(x[~test], residual[~test])
        pred = (x[test] - head["mean"]) / head["scale"] @ head["weights"] + head["bias"]
        metrics[name] = error(q[test] + pred)
    np.savez(out / f"{task}.npz", **head)
    return {
        "task": task,
        "train_episodes": len(episode_ids) - len(test_ids),
        "test_episodes": test_ids,
        "sampled_train": int((~test).sum()),
        "sampled_test": int(test.sum()),
        "episode_macro_mae": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=[*PROMPTS, "all"], default="all")
    parser.add_argument("--data", type=Path, default=Path("data/eai"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for task in PROMPTS if args.task == "all" else [args.task]:
        row = evaluate(task, args.data, args.out)
        row.update(seed=SEED, frame_stride=STRIDE, ridge=RIDGE)
        (args.out / f"{task}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(task, row["episode_macro_mae"], flush=True)


if __name__ == "__main__":
    main()
