"""Shared MuJoCo bench. Coordinates are metres from the operator-side left corner."""

import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np

from .cameras import WRIST_XYAXES, add_front
from .joints import JOINTS

ASSETS = Path(__file__).resolve().parents[1] / "assets/so101.zip"
# Inner edges of the tape in Fig. 2, in metres. All strips share y=[.168,.332].
ZONES = {"left": (0.038, 0.204), "middle": (0.222, 0.378), "right": (0.396, 0.562)}
Y = (0.168, 0.332)
HALF = 0.015


def make_robot():
    with ZipFile(ASSETS) as archive:
        urdf = ET.fromstring(archive.read("so101.urdf"))
        files = {
            Path(p).name: archive.read(p)
            for p in archive.namelist()
            if p.endswith(".stl")
        }
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", Path(mesh.get("filename")).name)
    compiler = ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler")
    compiler.set("fusestatic", "false")
    return mj.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"), assets=files)


def make_scene(task):
    if task not in ("lift", "stack", "sort"):
        raise ValueError(task)
    sides = ("left", "right") if task == "sort" else ("right",)
    cubes = ("red",) if task == "lift" else ("red", "green")
    spec = mj.MjSpec()
    spec.option.timestep = 0.002
    world = spec.worldbody
    world.add_geom(
        name="table",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.60, 0.30, -0.02],
        size=[0.60, 0.30, 0.02],
        rgba=[0.8, 0.8, 0.8, 1],
    )
    world.add_light(pos=[0.30, 0.15, 0.8], dir=[0, 0, -1])
    world.add_camera(name="overhead", pos=[0.30, 0.25, 0.8], quat=[1, 0, 0, 0], fovy=50)
    add_front(world)
    # Visual-only tape; physics and reset distributions stay shared with the experts.
    for x in (0.029, 0.213, 0.387, 0.571):
        start = 0 if x in (0.213, 0.387) else 0.15
        world.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[x, (start + 0.35) / 2, 0.0001],
            size=[0.009, (0.35 - start) / 2, 0.0001],
            rgba=[0.03, 0.03, 0.03, 1],
            contype=0,
            conaffinity=0,
        )
    for y in (0.159, 0.341):
        world.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.3, y, 0.00012],
            size=[0.28, 0.009, 0.0001],
            rgba=[0.03, 0.03, 0.03, 1],
            contype=0,
            conaffinity=0,
        )
    for label, (low, high) in ZONES.items():
        world.add_site(
            name=label,
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[(low + high) / 2, sum(Y) / 2, 0.0002],
            size=[(high - low) / 2, (Y[1] - Y[0]) / 2, 0.0002],
            rgba=[0.25, 0.3, 0.36, 0.2],
        )
    for side in sides:
        x = 0.119 if side == "left" else 0.481
        frame = world.add_frame(pos=[x, 0.025, 0], quat=[2**-0.5, 0, 0, 2**-0.5])
        robot = make_robot()
        robot.body("camera_link").add_camera(name="wrist", xyaxes=WRIST_XYAXES, fovy=50)
        spec.attach(robot, prefix=f"{side}_", frame=frame)
        for joint in JOINTS:
            name = f"{side}_{joint}"
            actuator = spec.add_actuator(
                name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT
            )
            actuator.set_to_position(30.0, kv=0.8)
            actuator.forcelimited = True
            actuator.forcerange = [-2.94, 2.94]
    for cube in cubes:
        body = world.add_body(name=cube, pos=[0.45, 0.25, HALF])
        body.add_freejoint(name=f"{cube}_free")
        body.add_geom(
            name=f"{cube}_box",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[HALF] * 3,
            mass=0.020,
            rgba=[0.85, 0.1, 0.1, 1] if cube == "red" else [0.1, 0.7, 0.1, 1],
        )
    model = spec.compile()
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    # The URDF collision meshes overlap inside a single assembled arm.
    # Preserve contacts with the table, cubes and the opposite arm.
    for i in range(model.ngeom):
        name = model.body(model.geom_bodyid[i]).name
        if name.startswith("left_"):
            model.geom_contype[i], model.geom_conaffinity[i] = 4, 3
        elif name.startswith("right_"):
            model.geom_contype[i], model.geom_conaffinity[i] = 2, 5
    for i in range(model.nu):
        dof = model.jnt_dofadr[model.actuator_trnid[i, 0]]
        model.dof_armature[dof] = 0.01
    return model


def reset_scene(model, task, seed):
    data = mj.MjData(model)
    rng = np.random.default_rng(seed)
    lo, hi = ZONES["middle" if task == "sort" else "right"]
    placed = []
    for cube in ["red"] if task == "lift" else ["red", "green"]:
        while True:
            xy = rng.uniform([lo + HALF, Y[0] + HALF], [hi - HALF, Y[1] - HALF])
            if all(np.max(np.abs(xy - other)) > 2 * HALF + 0.002 for other in placed):
                break
        placed.append(xy)
        data.joint(f"{cube}_free").qpos[:3] = [*xy, HALF]
    mj.mj_forward(model, data)
    return data
