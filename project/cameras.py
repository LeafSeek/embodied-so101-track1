"""Course front-camera registration, Brown distortion and SO-101 wrist views."""

from functools import lru_cache

import cv2
import mujoco as mj
import numpy as np

SIZE = (640, 480)
K = np.array(
    [[570.21740069, 0, 327.45975405], [0, 570.1797441, 260.83642155], [0, 0, 1.0]]
)
D = np.array([-0.735413911, 0.949258417, 0.000189059234, -0.00200351391, -0.864150312])
# Measured stripe centres on the table, manually annotated on examples/front_camera.png.
# Fit to the first four. The unobstructed outer corner is held out.
TABLE_POINTS = np.array(
    [
        [0.387, 0.159, 0],
        [0.213, 0.159, 0],
        [0.387, 0.341, 0],
        [0.213, 0.341, 0],
        [0.571, 0.341, 0],
    ]
)
PIXELS = np.array(
    [[231.0, 92.0], [468.0, 88.0], [236.0, 343.0], [477.0, 340.0], [40.0, 328.0]]
)
CV_TO_GL = np.diag([1.0, -1.0, -1.0])
# SAPIEN camera forward +X, left +Y, up +Z. MuJoCo looks along -Z.
WRIST_XYAXES = [0, -1, 0, 0, 0, 1]


@lru_cache(maxsize=1)
def front_pose():
    ok, rot, t = cv2.solvePnP(
        TABLE_POINTS[:4], PIXELS[:4], K, D, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        raise RuntimeError("Front-camera planar registration failed")
    world_from_cv = cv2.Rodrigues(rot)[0].T
    return -world_from_cv @ t.ravel(), world_from_cv @ CV_TO_GL


def add_front(world):
    position, axes = front_pose()
    # Wide square-pixel pinhole source. The output remap supplies calibrated fx, fy and pp.
    world.add_camera(
        name="front", pos=position, xyaxes=axes[:, :2].T.ravel(), fovy=SOURCE_FOVY
    )


SOURCE_FOVY = float(np.degrees(2 * np.arctan(0.75 * np.tan(np.radians(117.12 / 2)))))


@lru_cache(maxsize=1)
def front_remap():
    w, h = SIZE
    f = h / (2 * np.tan(np.radians(SOURCE_FOVY / 2)))
    source = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pixels = np.stack((u, v), axis=-1).astype(np.float32).reshape(-1, 1, 2)
    return cv2.undistortPoints(pixels, K, D, P=source).reshape(h, w, 2)


class Views:
    def __init__(self, model, task):
        self.renderer = mj.Renderer(model, height=SIZE[1], width=SIZE[0])
        self.names = {"front": "front"}
        if task == "sort":
            self.names.update(left_wrist="left_wrist", right_wrist="right_wrist")
        else:
            self.names["wrist"] = "right_wrist"

    def frame(self, data, camera):
        self.renderer.update_scene(data, camera=self.names[camera])
        rgb = self.renderer.render()
        if camera == "front":
            rgb = cv2.remap(
                rgb,
                front_remap(),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        return rgb

    def close(self):
        self.renderer.close()
