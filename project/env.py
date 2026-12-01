"""Gymnasium physics bench for privileged experts, with explicit episode criteria."""

import gymnasium as gym
import mujoco as mj
import numpy as np

from .scene import HALF, Y, ZONES, make_scene, reset_scene


class Bench(gym.Env):
    def __init__(self, task):
        self.task = task
        self.model = make_scene(task)
        joints = self.model.actuator_trnid[:, 0]
        self.addr = self.model.jnt_qposadr[joints]
        low, high = self.model.jnt_range[joints].T
        self.action_space = gym.spaces.Box(low, high, dtype=np.float64)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self.model.nq,), np.float64
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.data = reset_scene(self.model, self.task, self.np_random)
        self.steps = self.streak = 0
        return self.data.qpos.copy(), {}

    def contact(self, body_a, body_b):
        a, b = (self.model.body(name).id for name in (body_a, body_b))
        for contact in self.data.contact:
            pair = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if contact.dist <= 0 and set(pair) == {a, b}:
                return True
        return False

    def still(self, name):
        velocity = self.data.joint(name + "_free").qvel
        return (
            np.linalg.norm(velocity[:3]) < 0.015 and np.linalg.norm(velocity[3:]) < 0.5
        )

    def in_zone(self, name, zone):
        body = self.data.body(name)
        x, y, z = body.xpos
        dx, dy, dz = np.abs(body.xmat.reshape(3, 3)).sum(axis=1) * HALF
        lo, hi = ZONES[zone]
        return (
            lo <= x - dx
            and x + dx <= hi
            and Y[0] <= y - dy
            and y + dy <= Y[1]
            and abs(z - dz) < 0.003
            and self.still(name)
        )

    def satisfies(self):
        red = self.data.body("red")
        if self.task == "lift":
            extent_z = np.abs(red.xmat.reshape(3, 3)[2]).sum() * HALF
            return (
                red.xpos[2] - extent_z >= 0.05
                and self.contact("red", "right_gripper_link")
                and self.contact("red", "right_moving_jaw_so101_v1_link")
            )
        if self.task == "sort":
            return self.in_zone("red", "right") and self.in_zone("green", "left")
        green = self.data.body("green")
        offset = red.xpos - green.xpos
        return (
            np.linalg.norm(offset[:2]) <= 0.006
            and abs(offset[2] - 0.03) <= 0.004
            and abs(green.xpos[2] - HALF) < 0.003
            and self.contact("red", "green")
            and self.still("red")
            and self.still("green")
            and not self.contact("red", "right_gripper_link")
            and not self.contact("red", "right_moving_jaw_so101_v1_link")
        )

    def step(self, action):
        if not self.action_space.contains(np.asarray(action, dtype=np.float64)):
            raise ValueError("Expected finite joint targets in model limits (radians)")
        self.data.ctrl[:] = action
        mj.mj_step(self.model, self.data, nstep=10)
        mj.mj_forward(self.model, self.data)
        self.steps += 1
        self.streak = self.streak + 1 if self.satisfies() else 0
        success = self.streak >= (1 if self.task == "lift" else 10)
        return (
            self.data.qpos.copy(),
            float(success),
            success,
            self.steps >= 300 and not success,
            {"success": success},
        )
