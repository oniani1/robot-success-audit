"""E4: run scripted behaviours through the UNMODIFIED official episode function
simpler_env.evaluation.maniskill2_evaluator.run_maniskill2_eval_single_episode, with the kwargs of
scripts/octo_bridge.sh. Only image extraction / video writing / the obs_mode are stubbed (no renderer here).

Behaviours:
  hold     - grasp, carry, hover over target with an air gap, never release            (expected: success)
  place    - same but release at step 40 (sanity: a real placement)                    (expected: success)
  transient- hover over target for a few steps, then carry back and drop at the start  (shows last-step scoring)
  term     - like transient, but emits terminate_episode=1 right after the first success (RT-1-style early stop)
Writes official_loop.csv.
"""
import csv
import io
import os
import shutil
import sys
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

import headless_simpler as hs  # noqa: E402
import simpler_env.evaluation.maniskill2_evaluator as ev  # noqa: E402
from mani_skill2_real2sim import ASSET_DIR  # noqa: E402
from scripted import CarryAndHold  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "jobs":
    HERE = os.path.dirname(HERE)
TMP = os.path.join(HERE, "tmp_official_logs")
TOL = {"carrot": 0.02, "spoon": 0.02, "stack": 0.02, "eggplant": 0.06}
CFG = {
    "carrot": dict(env_name="PutCarrotOnPlateInScene-v0", robot_name="widowx", scene_name="bridge_table_1_v1", overlay="bridge_real_eval_1.png", x=0.147, y=0.028, steps=60),
    "spoon": dict(env_name="PutSpoonOnTableClothInScene-v0", robot_name="widowx", scene_name="bridge_table_1_v1", overlay="bridge_real_eval_1.png", x=0.147, y=0.028, steps=60),
    "stack": dict(env_name="StackGreenCubeOnYellowCubeBakedTexInScene-v0", robot_name="widowx", scene_name="bridge_table_1_v1", overlay="bridge_real_eval_1.png", x=0.147, y=0.028, steps=60),
    "eggplant": dict(env_name="PutEggplantInBasketScene-v0", robot_name="widowx_sink_camera_setup", scene_name="bridge_table_1_v2", overlay="bridge_sink.png", x=0.127, y=0.06, steps=120),
}


class InfoSpy(gym.Wrapper):
    def __init__(self, env, model):
        super().__init__(env)
        self.model = model
        model.env = self

    def step(self, action):
        out = self.env.step(action)
        self.model.infos.append(out[4])
        return out


class ScriptedModel:
    def __init__(self, task, mode):
        self.task, self.mode = task, mode
        self.env, self.pol, self.infos = None, None, []
        self.terminated_at = None

    def reset(self, task_description):
        self.pol, self.infos, self.terminated_at = None, [], None

    def step(self, image, task_description):
        u = self.env.unwrapped
        if self.pol is None:
            th, sh = u.episode_target_obj_bbox_world / 2, u.episode_source_obj_bbox_world / 2
            hover_dz = th[2] + sh[2] + TOL[self.task] - 0.006
            kw = {}
            if self.mode == "place":
                kw = dict(release_at=40)
                hover_dz = th[2] + sh[2] + 0.004
            elif self.mode in ("transient", "term"):
                kw = dict(away_after=34, release_at=46)
            self.pol = CarryAndHold(u, hover_dz=hover_dz, **kw)
        a = self.pol.act()
        term = 0.0
        if self.mode == "term" and self.infos and self.infos[-1]["success"] and self.terminated_at is None:
            term = 1.0
            self.terminated_at = len(self.infos)
        return a, {"world_vector": a[:3], "rot_axangle": a[3:6], "gripper": a[6:7], "terminate_episode": np.array([term])}

    def visualize_epoch(self, *args, **kwargs):
        pass


MODEL = {}
ev.build_maniskill2_env = lambda env_name, **kw: InfoSpy(hs.make_raw(env_name, **kw), MODEL["m"])
ev.get_image_from_maniskill2_obs_dict = lambda env, obs, camera_name=None: np.zeros((4, 4, 3), np.uint8)
ev.write_video = lambda *a, **k: None

rows = []
episodes = [int(x) for x in os.environ.get("AUDIT_EPISODES", "").split(",") if x] or [0, 1, 2, 3]
for task, c in CFG.items():
    for mode in ("hold", "place", "transient", "term"):
        for ep in episodes:
            m = ScriptedModel(task, mode)
            MODEL["m"] = m
            buf = io.StringIO()
            with redirect_stdout(buf):
                verdict = ev.run_maniskill2_eval_single_episode(
                    model=m, ckpt_path="scripted", robot_name=c["robot_name"], env_name=c["env_name"], scene_name=c["scene_name"],
                    robot_init_x=c["x"], robot_init_y=c["y"], robot_init_quat=np.array([0, 0, 0, 1.0]),
                    control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos", obj_episode_id=ep,
                    additional_env_build_kwargs={}, rgb_overlay_path=str(ASSET_DIR / "real_inpainting" / c["overlay"]),
                    control_freq=5, sim_freq=500, max_episode_steps=c["steps"], logging_dir=TMP)
            succ = [i + 1 for i, inf in enumerate(m.infos) if inf["success"]]
            last = m.infos[-1]
            log_last = m.pol.log[-1] if m.pol.log else {}
            row = dict(task=task, mode=mode, episode=ep, official_return=bool(verdict), steps_run=len(m.infos),
                       terminated_by_model_at=m.terminated_at, success_steps_n=len(succ),
                       first_success_step=succ[0] if succ else -1, last_success=bool(last["success"]),
                       grasped_at_last_step=bool(last["is_src_obj_grasped"]),
                       episode_stats=str({k: bool(v) for k, v in last["episode_stats"].items()}))
            rows.append(row)
            print(row, flush=True)
            m.env.close()

shutil.rmtree(TMP, ignore_errors=True)
with open(os.path.join(HERE, "official_loop.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nSUMMARY official_return by task/mode:")
for task in CFG:
    for mode in ("hold", "place", "transient", "term"):
        rs = [r for r in rows if r["task"] == task and r["mode"] == mode]
        print(f"  {task:8s} {mode:9s}: official success {sum(r['official_return'] for r in rs)}/{len(rs)}; "
              f"episodes with >=1 success step {sum(r['success_steps_n'] > 0 for r in rs)}/{len(rs)}; "
              f"grasped at final step {sum(r['grasped_at_last_step'] for r in rs)}/{len(rs)}")
