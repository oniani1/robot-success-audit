"""Shared helpers for the SimplerEnv Bridge success-predicate audit (physics-only build, see headless_simpler)."""
import numpy as np
import sapien.core as sapien
from transforms3d.quaternions import mat2quat, qmult, qinverse, quat2mat
from transforms3d.euler import euler2quat
from scipy.spatial.transform import Rotation

GRIP_OPEN, GRIP_CLOSE = 1.0, -1.0


def shape_world_vertices(actor):
    pts = []
    for s in actor.get_collision_shapes():
        g = s.geometry
        T = (actor.pose * s.get_local_pose()).to_transformation_matrix()
        if hasattr(g, "vertices"):
            v = np.asarray(g.vertices) * np.asarray(getattr(g, "scale", [1, 1, 1]))
        elif hasattr(g, "half_lengths"):
            h = np.asarray(g.half_lengths)
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
        elif hasattr(g, "radius") and hasattr(g, "half_length"):
            r, hl = g.radius, g.half_length
            v = np.array([[sx * (hl + r), sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        elif hasattr(g, "radius"):
            r = g.radius
            v = np.array([[sx * r, sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        else:
            continue
        pts.append(v @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(pts, 0) if pts else np.zeros((0, 3))


def world_aabb(actor):
    v = shape_world_vertices(actor)
    return v.min(0), v.max(0)


def contacts_of(scene, actor, min_impulse=1e-6):
    """{other_actor_name: total impulse norm} for contacts with nonzero impulse, plus min separation per pair."""
    out = {}
    for c in scene.get_contacts():
        if c.actor0.name == actor.name:
            other = c.actor1.name
        elif c.actor1.name == actor.name:
            other = c.actor0.name
        else:
            continue
        imp = np.linalg.norm(np.sum([p.impulse for p in c.points], axis=0)) if len(c.points) else 0.0
        sep = min([p.separation for p in c.points]) if len(c.points) else np.inf
        prev = out.get(other, (0.0, np.inf))
        out[other] = (prev[0] + imp, min(prev[1], sep))
    return {k: v for k, v in out.items() if v[0] > min_impulse}, out


def finger_dir_xy(u):
    links = {l.name: l for l in u.agent.robot.get_links()}
    d = links["left_finger_link"].pose.p - links["right_finger_link"].pose.p
    d = d[:2] / (np.linalg.norm(d[:2]) + 1e-9)
    return d


def wrap_half_pi(a):
    """Gripper is symmetric: wrap to (-pi/2, pi/2]."""
    a = (a + np.pi) % (2 * np.pi) - np.pi
    if a > np.pi / 2:
        a -= np.pi
    elif a <= -np.pi / 2:
        a += np.pi
    return a


class EETargetPolicy:
    """Drives the official arm controller (arm_pd_ee_target_delta_pose_align2) toward world-frame TCP waypoints.

    Uses only env.step(action); privileged state (TCP/object poses, controller target) is read to compute actions.
    """

    def __init__(self, u, max_step=0.03, max_rot=0.3):
        self.u = u
        self.max_step = max_step
        self.max_rot = max_rot

    @property
    def ctrl(self):
        return self.u.agent.controller.controllers["arm"]

    def base_pose(self):
        return self.u.agent.robot.pose

    def target_world(self):
        return self.base_pose() * self.ctrl._target_pose

    def action_to(self, p_world, q_world, gripper):
        base = self.base_pose()
        tgt_base = base.inv() * sapien.Pose(p_world, q_world)
        prev = self.ctrl._target_pose
        dp = tgt_base.p - prev.p
        n = np.linalg.norm(dp)
        if n > self.max_step:
            dp = dp * self.max_step / n
        dq = qmult(tgt_base.q, qinverse(prev.q))
        rv = Rotation.from_quat(np.r_[dq[1:], dq[0]]).as_rotvec()
        rn = np.linalg.norm(rv)
        if rn > self.max_rot:
            rv = rv * self.max_rot / rn
        return np.r_[dp, rv, gripper].astype(np.float64)

    def tcp_err(self, p_world):
        return np.linalg.norm(self.u.tcp.pose.p - p_world)


def yaw_aligned_tcp_quat(u, obj):
    """TCP orientation = current TCP orientation rotated about world z so the finger axis lies along the
    object's local y (short) axis."""
    R_obj = quat2mat(obj.pose.q)
    short_axis = R_obj[:2, 1] / (np.linalg.norm(R_obj[:2, 1]) + 1e-9)
    f = finger_dir_xy(u)
    ang = wrap_half_pi(np.arctan2(short_axis[1], short_axis[0]) - np.arctan2(f[1], f[0]))
    return qmult(euler2quat(0, 0, ang), u.tcp.pose.q), ang


def eval_summary(u, **kw):
    ev = u.evaluate(**kw)
    return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in ev.items() if k != "episode_stats"}
