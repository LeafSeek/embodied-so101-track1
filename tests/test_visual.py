"""Regressions at the shared boundaries used by all three task owners."""

import unittest

import cv2
import mujoco as mj
import numpy as np

from project.cameras import CV_TO_GL, D, K, Views
from project.env import Bench
from project.joints import JointMap, course_state
from project.policy import Policy
from project.visual import VisualRollout


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Bench("sort")

    def test_left_right_order_and_incomplete_sort(self):
        left, right = np.arange(6), np.arange(6, 12)
        np.testing.assert_array_equal(
            course_state({"left_arm": left, "right_arm": right}, 12), np.arange(12)
        )
        for invalid in (
            {"arm": left},
            {"left_arm": left},
            {"arm": [np.nan] * 12},
            {"left_arm": np.zeros(5), "right_arm": np.zeros(7)},
        ):
            with self.assertRaises(ValueError):
                course_state(invalid, 12)

    def test_joint_units_and_all_chunk_limits(self):
        joints = JointMap("sort", self.env.model)
        native = np.linspace(-54.0, 66.0, 12)
        native[5::6] = [13.0, 31.0]
        np.testing.assert_allclose(
            joints.to_native(joints.to_radians(native)), native, atol=1e-12
        )
        np.testing.assert_allclose(
            joints.to_radians(joints.to_native(np.zeros(12))), 0, atol=1e-13
        )
        extremes = np.array([[-1e6] * 12, [1e6] * 12])
        lo, hi = joints.bounded_chunk(extremes)
        np.testing.assert_allclose(joints.to_radians(lo), joints.low)
        np.testing.assert_allclose(joints.to_radians(hi), joints.high)
        for invalid in (
            np.zeros(12),
            np.empty((0, 12)),
            np.ones((2, 6)),
            np.full((2, 12), np.inf),
        ):
            with self.assertRaises(ValueError):
                joints.bounded_chunk(invalid)

    def test_rgb_projection_and_wrist_link_frames(self):
        env = self.env
        env.reset(seed=1000)
        views = Views(env.model, "sort")
        self.addCleanup(views.close)
        rgb = views.frame(env.data, "front").astype(float)
        y, x = np.where(
            (rgb[:, :, 0] > 1.5 * rgb[:, :, 1] + 15)
            & (rgb[:, :, 0] > 1.5 * rgb[:, :, 2] + 15)
        )
        camera = env.data.cam("front")
        rot = CV_TO_GL @ camera.xmat.reshape(3, 3).T
        uv = cv2.projectPoints(
            env.data.body("red").xpos.reshape(1, 3),
            cv2.Rodrigues(rot)[0],
            -rot @ camera.xpos,
            K,
            D,
        )[0].ravel()
        self.assertLess(np.linalg.norm(uv - [x.mean(), y.mean()]), 6)
        for angle in (0, 0.4):
            env.data.joint("left_wrist_flex").qpos[0] = angle
            mj.mj_forward(env.model, env.data)
            for side in ("left", "right"):
                link = env.data.body(side + "_camera_link")
                cam = env.data.cam(side + "_wrist")
                rotation = cam.xmat.reshape(3, 3)
                np.testing.assert_allclose(cam.xpos, link.xpos, atol=1e-10)
                np.testing.assert_allclose(
                    -rotation[:, 2], link.xmat.reshape(3, 3)[:, 0], atol=1e-10
                )
                np.testing.assert_allclose(
                    rotation[:, 1], link.xmat.reshape(3, 3)[:, 2], atol=1e-10
                )

    def test_observation_boundary_and_chunk_reset(self):
        class ChunkPolicy:
            def get_action(self, obs):
                self.obs = obs
                return np.stack([np.zeros(12), np.full(12, 25.0)])

        env = self.env
        env.reset(seed=1000)
        policy = ChunkPolicy()
        visual = VisualRollout(env, policy)
        self.addCleanup(visual.close)
        first, second = visual.step_target(), visual.step_target()
        self.assertFalse(np.allclose(first, second))
        self.assertEqual(set(policy.obs), {"state", "prompt", "images"})
        self.assertEqual(
            set(policy.obs["images"]), {"front", "left_wrist", "right_wrist"}
        )
        self.assertEqual(set(policy.obs["state"]), {"arm"})
        self.assertEqual(len(visual.inference_ms), 1)
        visual.reset()
        np.testing.assert_allclose(first, visual.step_target())
        bad = dict(policy.obs, images={"front": np.zeros((2, 2, 3))})
        with self.assertRaises(ValueError):
            Policy().get_action(bad)
