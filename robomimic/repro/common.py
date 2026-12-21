"""Shared helpers: build the pinned robosuite env from a robomimic dataset and
extract per-state diagnostics next to the unmodified `_check_success()`."""
import json
import os
import sys

import h5py
import numpy as np

os.environ.setdefault("MUJOCO_GL", "wgl")

import robomimic.utils.env_utils as EnvUtils  # noqa: E402
import robomimic.utils.file_utils as FileUtils  # noqa: E402

DATA_ROOT = r"<data>\downloads\robomimic\data"
OUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TASKS = ["lift", "can", "square", "tool_hang", "transport"]


def dataset_path(task):
    return os.path.join(DATA_ROOT, task, "low_dim_v141.hdf5")


def make_env(task, render=False):
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path(task))
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=render, use_image_obs=False
    )
    return env, env_meta


def reset_to(env, state, model=None):
    """robomimic 0.3.0 EnvRobosuite.reset_to without building observations.
    Returns True if the model was (re)compiled. The extra hard reset robomimic
    performs first is skipped: reset_from_xml_string rebuilds the sim anyway, and
    recompiling an identical XML is skipped because it costs ~2 s per demo."""
    raw = env.env
    reloaded = False
    if model is not None and getattr(env, "_loaded_model", None) != model:
        raw.reset_from_xml_string(raw.edit_model_xml(model))
        raw.sim.reset()
        env._loaded_model = model
        reloaded = True
    raw.sim.set_state_from_flattened(state)
    raw.sim.forward()
    return reloaded


def demo_keys(f):
    return sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))


class Probe:
    """Geom-id sets and accessors for one task. Contacts are read straight from
    MuJoCo's contact array so that every robot geom counts, not only fingerpads."""

    def __init__(self, env, task):
        self.env = env
        self.raw = env.env
        self.task = task
        self.refresh()

    def refresh(self):
        raw = self.raw
        m = raw.sim.model
        self.m = m
        self.d = raw.sim.data
        self.robot_geoms = []
        self.pad_geoms = []
        for r in raw.robots:
            names = list(r.robot_model.contact_geoms) + list(r.gripper.contact_geoms)
            self.robot_geoms.append({m.geom_name2id(n) for n in names})
            pads = list(r.gripper.important_geoms["left_fingerpad"]) + list(r.gripper.important_geoms["right_fingerpad"])
            self.pad_geoms.append({m.geom_name2id(n) for n in pads})
        if self.task == "lift":
            self.obj = {"cube": raw.cube}
        elif self.task == "can":
            self.obj = {"can": [o for o in raw.objects if o.name == "Can"][0]}
        elif self.task == "square":
            self.obj = {"nut": raw.nuts[0]}
        elif self.task == "tool_hang":
            self.obj = {"tool": raw.tool, "frame": raw.frame, "stand": raw.stand}
        elif self.task == "transport":
            self.obj = {"payload": raw.transport.payload, "trash": raw.transport.trash}
        self.obj_geoms = {k: {m.geom_name2id(n) for n in o.contact_geoms} for k, o in self.obj.items()}
        self.obj_qvel = {}
        self.obj_body = {}
        for k, o in self.obj.items():
            j = o.joints[0] if o.joints else None
            if j is not None:
                a = m.get_joint_qvel_addr(j)
                self.obj_qvel[k] = a[0]
            self.obj_body[k] = m.body_name2id(o.root_body)
        if self.task == "transport":
            tb = raw.transport.target_bin
            trb = raw.transport.trash_bin
            self.base_geoms = {
                "payload": {m.geom_name2id(n) for n in tb.base_geoms},
                "trash": {m.geom_name2id(n) for n in trb.base_geoms},
            }

    def contacts(self):
        d = self.d._data
        n = d.ncon
        if n == 0:
            return np.zeros((0, 2), dtype=int)
        return np.stack([d.contact.geom1[:n], d.contact.geom2[:n]], axis=1)

    @staticmethod
    def touching(pairs, a, b):
        for g1, g2 in pairs:
            if (g1 in a and g2 in b) or (g1 in b and g2 in a):
                return True
        return False

    def obj_pos(self, k):
        return np.array(self.d.body_xpos[self.obj_body[k]])

    def obj_speed(self, k):
        if k not in self.obj_qvel:
            return float("nan")
        a = self.obj_qvel[k]
        return float(np.linalg.norm(self.d.qvel[a:a + 3]))

    def gripper_open(self, i=0):
        r = self.raw.robots[i]
        q = self.d.qpos[r._ref_gripper_joint_pos_indexes]
        return float(q[0] - q[1])

    def eef(self, i=0):
        return np.array(self.d.site_xpos[self.raw.robots[i].eef_site_id])
