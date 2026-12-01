"""Reproduce A's calibration evidence from the local course reference package and demonstrations."""

import argparse
import json
import platform
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from .cameras import CV_TO_GL, PIXELS, SIZE, TABLE_POINTS, D, K, Views, front_pose
from .env import Bench
from .joints import JOINTS, JointMap
from .policy import PROMPTS, Policy
from .visual import BoundedPolicy


def projection(position, axes):
    camera_from_world = CV_TO_GL @ axes.T
    return cv2.projectPoints(
        TABLE_POINTS,
        cv2.Rodrigues(camera_from_world)[0],
        -camera_from_world @ position,
        K,
        D,
    )[0][:, 0, :]


def camera_audit(reference):
    before = projection(np.array([0.316, 0.260, 0.407]), np.diag([-1.0, -1.0, 1.0]))
    after = projection(*front_pose())

    def err(pixels):
        return np.linalg.norm(pixels - PIXELS, axis=1)

    board = np.zeros((48, 3), np.float32)
    board[:, :2] = np.mgrid[:8, :6].T.reshape(-1, 2) * 30
    board_errors = {}
    for path in sorted((reference / "calibration/images").glob("*.jpg")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        ok, corners = cv2.findChessboardCorners(gray, (8, 6))
        if not ok:
            board_errors[path.name] = None
            continue
        cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        ok, r, t = cv2.solvePnP(board, corners, K, D)
        if not ok:
            raise ValueError(f"Unsolved checkerboard pose: {path}")
        residual = cv2.projectPoints(board, r, t, K, D)[0] - corners
        board_errors[path.name] = float(np.sqrt(np.mean(np.sum(residual**2, axis=2))))
    if not any(v is not None for v in board_errors.values()):
        raise ValueError("Missing usable reference checkerboard images")
    photo = Image.open(reference / "examples/front_camera.png").convert("RGB")
    panels = []
    for name, pred in [("Nominal pose", before), ("Fitted pose", after)]:
        im = photo.copy()
        draw = ImageDraw.Draw(im)
        for (x, y), (u, v) in zip(PIXELS, pred, strict=True):
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="lime", width=2)
            draw.line((u - 5, v, u + 5, v), fill="magenta", width=2)
            draw.line((u, v - 5, u, v + 5), fill="magenta", width=2)
        panels.append((name, im))
    return {
        "front_position_m": front_pose()[0].tolist(),
        "nominal_errors_px": err(before).tolist(),
        "fitted_errors_px": err(after).tolist(),
        "holdout_point_index": 4,
        "checkerboard_rms_px": board_errors,
    }, panels


def demo_audit(task, root, policy):
    env = Bench(task)
    env.reset(seed=1000)
    joints = JointMap(task, env.model)
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    names = [k + ".pos" for k in (joints.names if task == "sort" else JOINTS)]
    for k in ["observation.state", "action"]:
        assert features[k]["names"] == names
    views = Views(env.model, task)
    try:
        images = {}
        for key in views.names:
            video_key = "observation.images." + key
            assert features[video_key]["shape"] == [SIZE[1], SIZE[0], 3]
            clip = min((root / "videos" / video_key).rglob("*.mp4"))
            capture = cv2.VideoCapture(str(clip))
            try:
                ok, bgr = capture.read()
                if not ok or capture.get(cv2.CAP_PROP_POS_MSEC) != 0:
                    raise ValueError(f"Cannot decode initial frame of {clip}")
                images[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                capture.release()
        errors = np.zeros(env.model.nu)
        grid_errors = np.zeros_like(errors)
        frames = 0
        for path in sorted((root / "data").rglob("*.parquet")):
            table = pq.read_table(
                path, columns=["observation.state", "episode_index", "frame_index"]
            )
            for q in table["observation.state"].to_pylist():
                if frames == 0:
                    assert (
                        table["episode_index"][0].as_py()
                        == table["frame_index"][0].as_py()
                        == 0
                    )
                    first = np.array(q)
                ticks = joints.to_ticks(q)
                errors = np.maximum(
                    errors, np.abs(joints.to_native(joints.to_radians(q)) - q)
                )
                grid_errors = np.maximum(grid_errors, np.abs(ticks - ticks.round()))
                frames += 1
        assert frames == info["total_frames"]
        assert max(grid_errors) < 0.001 and max(errors) < 1e-10
        state = {"arm": first} if task == "sort" else {"right_arm": first}
        obs = {"prompt": PROMPTS[task], "state": state, "images": images}
        native_chunk = BoundedPolicy(task, env.model, policy).get_action(obs)
        env.data.qpos[env.addr] = joints.to_radians(first).clip(joints.low, joints.high)
        mj.mj_forward(env.model, env.data)
        panels = []
        for key, img in images.items():
            panels.extend(
                [
                    (f"{task} / recorded {key}", Image.fromarray(img)),
                    (
                        f"{task} / sim {key}",
                        Image.fromarray(views.frame(env.data, key)),
                    ),
                ]
            )
    finally:
        views.close()
    return {
        "joints": names,
        "frames": frames,
        "max_roundtrip_native": errors.tolist(),
        "max_distance_to_tick": grid_errors.tolist(),
        "episode0_frame0_state": first.tolist(),
        "bounded_action_native": native_chunk[0].tolist(),
    }, panels


def preview(panels, out):
    sheet = Image.new("RGB", (640, (len(panels) // 2) * 266), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (caption, img) in enumerate(panels):
        x = i % 2 * 320
        y = i // 2 * 266
        sheet.paste(img.resize((320, 240), Image.Resampling.LANCZOS), (x, y + 23))
        draw.text((x + 3, y + 4), caption, fill="black")
    sheet.save(out, quality=88)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("data/track1_details/track1_reference_scripts"),
    )
    p.add_argument("--data", type=Path, default=Path("data/eai"))
    p.add_argument("--out", type=Path, default=Path("runs/calibration"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cameras, panels = camera_audit(args.reference)
    results = {
        "host": platform.platform(),
        "mujoco": mj.__version__,
        "opencv": cv2.__version__,
        "cameras": cameras,
        "tasks": {},
    }
    policy = Policy()
    for task in PROMPTS:
        results["tasks"][task], task_panels = demo_audit(task, args.data / task, policy)
        panels.extend(task_panels)
    preview(panels, args.out / "views.jpg")
    (args.out / "audit.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
