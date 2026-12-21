"""Meta-World Basketball as the released TD-MPC2 checkpoints were trained on it, rebuilt on MuJoCo 3.

TD-MPC2 pinned Farama Metaworld 04be337a (March 2023): basketball-v2 on mujoco-py / MuJoCo 2.1.
metaworld 3.1.2 ships only v3 classes, so BasketballV2 subclasses SawyerBasketballEnvV3 and restores
the v2 behaviour that differs (see REPORT.md, "Compatibility"):
  * the v2 scene XML from 04be337a, which declares the ball before the arm. _set_obj_xyz writes
    qpos[9:12], so in v2 it overwrote arm joints j2-j4 and never moved the ball (fixed upstream in
    Metaworld PR #476, April 2024);
  * observations are read without a trailing mj_forward: mujoco-py's sim.step left kinematics,
    contacts and constraint forces at the start of the last substep;
  * gripper opening (obs[3]) measured between the end-effector sites, not the claw bodies;
  * no observation clipping, one reset_model per reset, no frame-stack refresh at reset;
  * a MuJoCo warning freezes the episode the way mujoco-py's MujocoException did.
The mocap weld is a parameter because MuJoCo changed weld semantics between 2.1 and 3.x. The default
is metaworld 3.x's MuJoCo-3 calibration: with it the v2 scripted expert passes 100/100 here, matching
the >= 98% that v2's own test_scripted_policies required. The literal 2.1 parameters (identity relpose,
torque scale 1) let the hand flip on MuJoCo 3 and the expert passes 16/50, so they are not faithful.
"""
from pathlib import Path

import mujoco
import numpy as np
from metaworld.envs.sawyer_basketball_v3 import SawyerBasketballEnvV3

V2_XML = Path(r'<data>\envs\v2assets-04be337\metaworld\envs\assets_v2\sawyer_xyz\sawyer_basketball.xml')

# eq_data = anchor(3), relpos(3), relquat(4), torquescale(1)
WELDS = {
    'v2': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1.0],     # MuJoCo 2.1 relpose = identity, no torque scaling existed
    'v3': [0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 5.0],    # metaworld 3.x, tuned so MuJoCo 3 "looked like MuJoCo 2"
    'norot': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.0],  # rotational residual off (MuJoCo 2.3.7 bug per Metaworld PR #493)
}

FAILED_INFO = dict(success=False, near_object=0.0, grasp_success=False, grasp_reward=0.0,
                   in_place_reward=0.0, obj_to_target=0.0, unscaled_reward=0.0)


class Ticks:
    """Ball centre after every physics substep (post-integration, read from qpos)."""

    def _init_ticks(self):
        m = self.model
        self.ball_adr = m.jnt_qposadr[m.body('bsktball').jntadr[0]]
        self.ticks = []

    def _tick(self):
        self.ticks.append(self.data.qpos[self.ball_adr:self.ball_adr + 3].copy())


class BasketballV2(Ticks, SawyerBasketballEnvV3):
    def __init__(self, xml=V2_XML, weld='v3'):
        self._xml = str(xml)
        self._weld = weld
        self.sim_warnings = 0
        super().__init__()
        self.max_path_length = 500
        self._init_ticks()

    @property
    def model_name(self):
        return self._xml

    def reset_mocap_welds(self):
        for i in range(self.model.neq):
            if self.model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD:
                self.model.eq_data[i, :11] = WELDS[self._weld]

    def _warning_count(self):
        return sum(w.number for w in self.data.warning)

    def do_simulation(self, ctrl, n_frames=None):
        if self.curr_path_length > self.max_path_length:
            raise ValueError('Maximum path length allowed by the benchmark has been exceeded')
        if self._did_see_sim_exception:
            return
        self.data.ctrl[:] = ctrl
        for _ in range(self.frame_skip if n_frames is None else n_frames):
            before = self._warning_count()
            mujoco.mj_step(self.model, self.data)
            if self._warning_count() > before:
                self.sim_warnings += 1
                self._did_see_sim_exception = True
            if hasattr(self, 'ticks'):
                self._tick()

    def _get_curr_obs_combined_no_goal(self):
        d = self.data
        gripper = np.linalg.norm(d.site('rightEndEffector').xpos - d.site('leftEndEffector').xpos)
        padded = np.zeros(14)
        padded[:7] = np.hstack((d.body('bsktball').xpos, d.body('bsktball').xquat))
        return np.hstack((d.body('hand').xpos, np.clip(gripper / 0.1, 0.0, 1.0), padded))

    def reset(self, seed=None, options=None):
        self.curr_path_length = 0
        self._did_see_sim_exception = False
        mujoco.mj_resetData(self.model, self.data)
        obs = self.reset_model()
        self.ticks = []
        return obs, {}

    def reset_model(self):
        self._reset_hand()
        goal = self.model.site('goal').id
        self.model.body('basket_goal').pos = self.goal.copy()
        self._target_pos = self.data.site_xpos[goal]
        goal_pos = self._get_state_rand_vec()
        basket_pos = goal_pos[3:]
        while np.linalg.norm(goal_pos[:2] - basket_pos[:2]) < 0.15:
            goal_pos = self._get_state_rand_vec()
            basket_pos = goal_pos[3:]
        self.obj_init_pos = np.concatenate((goal_pos[:2], [self.obj_init_pos[-1]]))
        self.model.body('basket_goal').pos = basket_pos
        # A live view, as in v2: the target follows the site after the next forward pass.
        self._target_pos = self.data.site_xpos[goal]
        self._set_obj_xyz(self.obj_init_pos)
        return self._get_obs()

    def step(self, action):
        assert len(action) == 4
        self.set_xyz_action(action[:3])
        self.do_simulation([action[-1], -action[-1]], n_frames=self.frame_skip)
        self.curr_path_length += 1
        for site in self._target_site_config:
            self._set_pos_site(*site)
        if self._did_see_sim_exception:
            return self._last_stable_obs, 0.0, False, False, dict(FAILED_INFO)
        self._last_stable_obs = self._get_obs()
        reward, info = self.evaluate_state(self._last_stable_obs, action)
        return self._last_stable_obs, reward, False, False, info


class BasketballV3(Ticks, SawyerBasketballEnvV3):
    """metaworld 3.1.2 basketball-v3 unchanged, except that substeps are recorded."""

    def __init__(self):
        super().__init__()
        self._init_ticks()

    def _step_mujoco_simulation(self, ctrl, n_frames):
        self.data.ctrl[:] = ctrl
        for _ in range(n_frames):
            mujoco.mj_step(self.model, self.data)
            self._tick()
        mujoco.mj_rnePostConstraint(self.model, self.data)

    def reset(self, seed=None, options=None):
        self.ticks = []
        out = super().reset(seed=seed, options=options)
        self.ticks = []
        return out


def goal_observable(env_cls, seed, **kwargs):
    """metaworld/envs/mujoco/env_dict.py create_observable_goal_envs() at 04be337a."""
    state = np.random.get_state()
    np.random.seed(seed)
    env = env_cls(**kwargs)
    env._partially_observable = False
    # v3 caches a goal-hidden observation space at construction and its step() clips to it.
    env.__dict__.pop('sawyer_observation_space', None)
    env._freeze_rand_vec = False
    env._set_task_called = True
    env.reset()
    env._freeze_rand_vec = True
    env.seed(seed)
    np.random.set_state(state)
    return env


def draw_rand_vec(env):
    """One v2 reset's draw from the global numpy stream, including the rejection loop."""
    space = env._random_reset_space
    while True:
        vec = np.random.uniform(space.low, space.high, size=space.low.size)
        if np.linalg.norm(vec[:2] - vec[3:5]) >= 0.15:
            return vec


def pad_forces(env):
    """Summed normal force of each finger pad on the ball, as SawyerXYZEnv.touching_object reads it."""
    m, d = env.model, env.data
    ball = m.geom('objGeom').id
    pads = m.geom('leftpad_geom').id, m.geom('rightpad_geom').id
    out = [0.0, 0.0]
    for c in d.contact:
        pair = c.geom1, c.geom2
        if ball in pair and c.efc_address >= 0:
            for k, pad in enumerate(pads):
                if pad in pair:
                    out[k] += d.efc_force[c.efc_address]
    return out


RIM_Z, ENTRY_Z, EXIT_Z = 0.249, 0.290, 0.208


def passages(xyz, hoop_xy, radius=0.034, need_entry=True, monotone=False):
    """Downward rim-plane crossings within `radius` of the hoop axis that reach EXIT_Z before rising
    back above the rim plane. need_entry: the ball was above ENTRY_Z earlier. monotone: z falls at
    every sample from the crossing to the exit (the project's basket_event.py rule)."""
    xyz = np.asarray(xyz)
    z = xyz[:, 2]
    found = []
    for i in np.flatnonzero((z[:-1] > RIM_Z) & (z[1:] <= RIM_Z)):
        f = (z[i] - RIM_Z) / (z[i] - z[i + 1])
        p = xyz[i] + f * (xyz[i + 1] - xyz[i])
        r = float(np.hypot(*(p[:2] - hoop_xy)))
        if r >= radius or (need_entry and not (z[:i + 1] > ENTRY_Z).any()):
            continue
        for j in range(i + 1, len(z)):
            if z[j] > RIM_Z or (monotone and z[j] >= z[j - 1]):
                break
            if z[j] < EXIT_Z:
                found.append(dict(cross=i, exit=j, r_mm=1000 * r))
                break
    return found


def down_crossings(xyz):
    z = np.asarray(xyz)[:, 2]
    return int(((z[:-1] > RIM_Z) & (z[1:] <= RIM_Z)).sum())
