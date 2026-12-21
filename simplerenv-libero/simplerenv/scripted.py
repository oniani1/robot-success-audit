"""Scripted WidowX pick-and-carry behaviour for the Bridge put-on tasks, issued only through env.step().

The behaviour never opens the gripper after grasping (unless `release_at` is set): it grasps the source,
lifts it, carries it over the target and lowers it to `hover_dz` (source COM height above target COM,
the quantity evaluate() thresholds), then holds it there.
"""
import numpy as np

from audit_common import GRIP_CLOSE, GRIP_OPEN, EETargetPolicy, contacts_of, shape_world_vertices, world_aabb, yaw_aligned_tcp_quat


class CarryAndHold:
    def __init__(self, u, hover_dz, final_xy_offset=(0.0, 0.0), release_at=None, away_after=None, terminate_at_first_success=False):
        self.u = u
        self.pol = EETargetPolicy(u)
        self.hover_dz = hover_dz
        self.final_xy_offset = np.asarray(final_xy_offset, dtype=float)
        self.release_at = release_at
        self.away_after = away_after
        self.terminate_at_first_success = terminate_at_first_success
        src = u.episode_source_obj
        self.q_grasp, self.yaw = yaw_aligned_tcp_quat(u, src)
        self.src0 = u.source_obj_pose.p.copy()
        # fingertip clearance: keep the lowest finger point >= 4 mm above the table surface
        links = {l.name: l for l in u.agent.robot.get_links()}
        fz = min(shape_world_vertices(links[n])[:, 2].min() for n in ("left_finger_link", "right_finger_link"))
        self.tip_below_tcp = u.tcp.pose.p[2] - fz
        self.table_z = world_aabb(src)[0][2]
        self.phase, self.n_in_phase, self.t = "pre", 0, 0
        self.tcp_to_src = None
        self.log = []

    def _grasp_z(self):
        return max(self.src0[2], self.table_z + self.tip_below_tcp + 0.004)

    def act(self):
        u, pol = self.u, self.pol
        tgt = u.target_obj_pose.p
        grip = GRIP_OPEN
        if self.phase == "pre":
            goal = np.r_[self.src0[:2], self.src0[2] + 0.07]
            nxt = "descend"
        elif self.phase == "descend":
            goal = np.r_[self.src0[:2], self._grasp_z()]
            nxt = "close"
        elif self.phase == "close":
            goal = np.r_[self.src0[:2], self._grasp_z()]
            grip = GRIP_CLOSE
            nxt = "lift"
        else:
            grip = GRIP_CLOSE
            if self.tcp_to_src is None:
                self.tcp_to_src = u.source_obj_pose.p - u.tcp.pose.p
            src_goal_xy = tgt[:2] + self.final_xy_offset
            lift_z = max(self.src0[2], tgt[2] + self.hover_dz) + 0.10
            if self.phase == "lift":
                goal = np.r_[u.tcp.pose.p[:2], lift_z - self.tcp_to_src[2]]
                nxt = "carry"
            elif self.phase == "carry":
                goal = np.r_[src_goal_xy - self.tcp_to_src[:2], lift_z - self.tcp_to_src[2]]
                nxt = "lower"
            elif self.phase in ("lower", "hold"):
                goal = np.r_[src_goal_xy - self.tcp_to_src[:2], tgt[2] + self.hover_dz - self.tcp_to_src[2]]
                nxt = "hold"
            elif self.phase == "away":
                goal = np.r_[self.src0[:2] + np.array([0.0, -0.02]), lift_z - self.tcp_to_src[2]]
                nxt = "away"
            if self.release_at is not None and self.t >= self.release_at:
                grip = GRIP_OPEN
        a = pol.action_to(goal, self.q_grasp, grip)
        # phase transitions on the commanded target (not the lagging TCP) + minimum dwell
        self.n_in_phase += 1
        err = pol.tcp_err(goal)
        limits = {"pre": 10, "descend": 6, "close": 4, "lift": 4, "carry": 10, "lower": 6, "hold": 10 ** 6, "away": 10 ** 6}
        done_phase = (self.phase == "close" and self.n_in_phase >= 4) or (self.phase not in ("close", "hold", "away") and (err < 0.006 or self.n_in_phase >= limits[self.phase]))
        if self.away_after is not None and self.t >= self.away_after and self.phase not in ("away",):
            self.phase, self.n_in_phase = "away", 0
        elif done_phase:
            self.phase, self.n_in_phase = nxt, 0
        self.t += 1
        return a

    def record(self, info):
        u = self.u
        src, tgt = u.episode_source_obj, u.episode_target_obj
        touching, _ = contacts_of(u._scene, src)
        slo, _ = world_aabb(src)
        _, thi = world_aabb(tgt)
        off = u.source_obj_pose.p - u.target_obj_pose.p
        rec = dict(t=self.t, phase=self.phase, success=bool(info["success"]), src_on_target=bool(info["src_on_target"]),
                   grasped=bool(info["is_src_obj_grasped"]), consecutive_grasp=bool(info["consecutive_grasp"]),
                   gripper_qpos=round(float(u.agent.robot.get_qpos()[-1]), 4),
                   xy_dist=round(float(np.linalg.norm(off[:2])), 4), dz=round(float(off[2]), 4),
                   gap_cm=round(float(slo[2] - thi[2]) * 100, 2),
                   touches=";".join(f"{k}:{v[0]:.1e}" for k, v in sorted(touching.items())))
        self.log.append(rec)
        return rec
