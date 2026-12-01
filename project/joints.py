"""Course follower coordinates and the provisional encoder-to-URDF convention."""

import json
from pathlib import Path

import numpy as np

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


FOLLOWERS = Path(__file__).resolve().parents[1] / "assets/calibration/followers.json"
# Simulation hypothesis: calibrated tick 2048 is URDF zero; increasing ticks are +q.
ZERO_TICK = 2048
RAD_PER_TICK = 2 * np.pi / 4096


def vector(value, size, label):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(
            f"{label} requires {size} finite joint values, got {value.shape}"
        )
    return value


def course_state(states, size):
    if size == 6:
        if "right_arm" not in states:
            raise ValueError("Single-arm observation requires right_arm")
        return vector(states["right_arm"], 6, "right_arm")
    if "arm" in states:
        return vector(states["arm"], 12, "Sort state.arm (left then right)")
    if not {"left_arm", "right_arm"} <= states.keys():
        raise ValueError("Sort requires both left_arm and right_arm, or a 12-value arm")
    return np.concatenate([vector(states[k], 6, k) for k in ("left_arm", "right_arm")])


class JointMap:
    def __init__(self, task, model):
        sides = ["left", "right"] if task == "sort" else ["right"]
        config = json.loads(FOLLOWERS.read_text())
        records = [config[side][j] for side in sides for j in JOINTS]
        self.names = [f"{side}_{j}" for side in sides for j in JOINTS]
        joint_ids = model.actuator_trnid[:, 0]
        if [model.joint(i).name for i in joint_ids] != self.names:
            raise ValueError("Actuator order differs from the course joint order")
        if any(r["drive_mode"] != 0 for r in records):
            raise ValueError("Expected follower calibration in drive_mode 0")
        self.tick_low = np.array([r["range_min"] for r in records])
        self.tick_span = np.array([r["range_max"] - r["range_min"] for r in records])
        self.unit_low = np.tile([-100.0] * 5 + [0.0], len(sides))
        self.unit_span = 100.0 - self.unit_low
        # Only command the intersection of the assumed follower and URDF limits.
        low, high = model.jnt_range[joint_ids].T
        self.low = np.maximum(low, self.to_radians(self.unit_low))
        self.high = np.minimum(high, self.to_radians(self.unit_low + self.unit_span))

    def to_ticks(self, native):
        q = vector(native, len(self.names), "course joint vector")
        return self.tick_low + (q - self.unit_low) / self.unit_span * self.tick_span

    def to_radians(self, native):
        return (self.to_ticks(native) - ZERO_TICK) * RAD_PER_TICK

    def to_native(self, radians):
        q = vector(radians, len(self.names), "model joint vector")
        ticks = q / RAD_PER_TICK + ZERO_TICK
        return self.unit_low + (ticks - self.tick_low) / self.tick_span * self.unit_span

    def bounded_chunk(self, native):
        chunk = np.asarray(native, dtype=np.float64)
        if (
            chunk.ndim != 2
            or chunk.shape[1] != len(self.names)
            or len(chunk) == 0
            or not np.isfinite(chunk).all()
        ):
            raise ValueError(
                f"Expected finite non-empty (H, {len(self.names)}) action chunk"
            )
        return np.clip(chunk, self.to_native(self.low), self.to_native(self.high))
