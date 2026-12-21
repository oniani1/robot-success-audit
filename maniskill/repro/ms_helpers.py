"""Shared helpers for the ManiSkill 3.0.1 repro scripts.

pd_ee_delta_pose needs pinocchio on the CPU backend, which the project venv lacks,
so scripted policies here solve IK themselves (forward kinematics read from the
installed Panda URDF, SciPy least squares) and send absolute `pd_joint_pos` targets.
Nothing here writes simulator state; the policies only send actions.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

os.environ.setdefault("MS_ASSET_DIR", r"<data>\downloads\maniskill-discover\assets")

import gymnasium as gym  # noqa: E402
import mani_skill  # noqa: E402
import mani_skill.envs  # noqa: E402,F401

DOWN = np.diag([1.0, -1.0, -1.0])  # TCP pointing down, fingers closing along world y


def _chain():
    urdf = mani_skill.PACKAGE_ASSET_DIR / "robots/panda/panda_v2.urdf"
    frames = []
    for joint in ET.parse(urdf).findall("joint"):
        origin = joint.find("origin")
        T = np.eye(4)
        T[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        T[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        if joint.get("type") == "revolute":
            assert joint.find("axis").get("xyz") == "0 0 1"
        frames.append(T)
        if joint.get("name") == "panda_hand_tcp_joint":
            return frames
    raise RuntimeError("tcp joint not found")


CHAIN = _chain()


def fk(q, base=(-0.615, 0.0, 0.0), base_yaw=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", base_yaw).as_matrix()
    T[:3, 3] = base
    rots = Rotation.from_euler("z", np.asarray(q)[:7, None]).as_matrix()
    for i, origin in enumerate(CHAIN):
        T = T @ origin
        if i < 7:
            T[:3, :3] = T[:3, :3] @ rots[i]
    return T


def ik(q0, target_p, target_R, bounds, base=(-0.615, 0.0, 0.0), base_yaw=0.0, rot_w=0.15):
    q0 = np.clip(np.asarray(q0, float)[:7], bounds[0] + 1e-4, bounds[1] - 1e-4)

    def residual(a):
        T = fk(a, base, base_yaw)
        return np.r_[T[:3, 3] - target_p, rot_w * (T[:3, :3] - target_R).ravel(), 0.002 * (a - q0)]

    return least_squares(residual, q0, bounds=bounds, max_nfev=200).x


class JointScript:
    """Turns a list of (tcp position, tcp rotation, gripper, n_move, n_hold) waypoints into
    in-bounds pd_joint_pos actions, interpolating linearly in joint space."""

    def __init__(self, env, base=(-0.615, 0.0, 0.0), base_yaw=0.0, agent=None):
        self.env = env
        space = env.action_space
        self.low, self.high = space.low, space.high
        self.bounds = (self.low[:7].astype(float), self.high[:7].astype(float))
        self.base, self.base_yaw = base, base_yaw
        a = agent if agent is not None else env.unwrapped.agent
        self.q = a.robot.get_qpos()[0, :7].cpu().numpy().astype(float)

    def solve(self, q, p, R, pos_tol=3e-3, rot_tol_deg=2.0):
        best = None
        for w in (0.15, 1.0):
            qt = ik(q, np.asarray(p, float), R, self.bounds, self.base, self.base_yaw, rot_w=w)
            T = fk(qt, self.base, self.base_yaw)
            perr = np.linalg.norm(T[:3, 3] - p)
            rerr = np.degrees(Rotation.from_matrix(T[:3, :3].T @ R).magnitude())
            if perr < pos_tol and rerr < rot_tol_deg:
                cost = np.abs(qt - q).sum()
                if best is None or cost < best[0]:
                    best = (cost, qt)
        return None if best is None else best[1]

    def plan(self, waypoints):
        actions = []
        q = self.q
        for p, R, grip, n_move, n_hold in waypoints:
            qt = self.solve(q, p, R)
            if qt is None:
                raise RuntimeError(f"IK failed for target {p}")
            for j in range(1, n_move + n_hold + 1):
                a = np.r_[q + (qt - q) * min(1.0, j / max(n_move, 1)), grip].astype(np.float32)
                actions.append(np.clip(a, self.low, self.high))
            q = qt
        self.q = q
        return actions


def peg_axis(q_wxyz):
    """World direction of a body's local x axis (the long axis of ManiSkill pegs)."""
    w, x, y, z = q_wxyz
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
