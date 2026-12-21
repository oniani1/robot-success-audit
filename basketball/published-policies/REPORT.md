# Published Basketball policies: dunk or hold?

Reviewer audit, 18 December 2026. New experiment plus protocol survey. Everything here was run on this
machine. Code is in this folder, raw traces are under `<data>\runs\`.

## Bottom line

- **The published, reward-trained Basketball policies hold the ball. None of them dunks it.** TD-MPC2's three
  released `mw-basketball` checkpoints were run under TD-MPC2's own conventions (100 steps, action repeat 2,
  final-step scoring) on 100 layouts each. They passed **300/300**, matching the 100% TD-MPC2 reports. There
  were **0 basket passages** in 300 episodes, and still 0 when the episodes ran on to 250 steps (the full
  500-env-step v2 horizon). A Sample Factory APPO expert, published on Hugging Face by a JAT author and
  trained with JAT's expert pipeline, passed 100/100 deterministically with 0 passages in 500-step episodes.
- What they do instead: grasp the ball, reach the zone at median agent step 24–26, and park the ball about
  45 mm off the hoop axis (over the rim ring) and about 46 mm above the rim plane. They keep it there, gripped
  by both pads, until the episode ends. Through step 100 the gripper stayed closed in 299 of 300 TD-MPC2
  episodes; the exception was seed 3, which loosened once, and that ball later fell beside the hoop. Seeds 1
  and 3 had both pads on the ball at first success in 100/100 episodes. Seed 2 re-grips during the lift, so
  only 42/100 had both pads at that exact step, but all of them did within 9 env steps.
- Passages happened only by accident: sampled actions (SF 3/100; TD-MPC2 seed 3 with `evaluate.py`'s sampling
  1/30) or the v3 environment, which is out of distribution for these weights (TD-MPC2 seed 3, 2/50). Every
  one of these balls was already credited in the zone, then slipped and fell through. All of them were
  any-step successes and final-step failures.
- The field mixes protocols. TD-MPC2 and MoDem score the final step. garage, Farama/Meta-World+, MWM, DrM,
  DP3, LeRobot, RLinf and Evo-1 score any step, often ending the episode at the first success. So TD-MPC2's
  100% and DP3's 98% on Basketball are not the same measurement.
- Version caveat: these checkpoints, DP3, and the article's own ml-jku archive all come from basketball-v2
  before Metaworld PR #476 (April 2024). In that version the ball **always** started at (0, 0.6, 0.03): I
  verified this in all 10,000 archive episodes. No v2 code runs on native Windows, so the v2 environment was
  rebuilt on MuJoCo 3. It reproduces the v2 expert's success rate, the reset states recorded in real v2 data,
  and the SF expert's published return (Section 4).

## 1. What exists

| Checkpoint | Source (pinned) | Trained on | Run here? |
|---|---|---|---|
| TD-MPC2 single-task `mw-basketball-{1,2,3}.pt` (5M params, metadata date 2023-06-03) | [huggingface.co/nicklashansen/tdmpc2@8fb2a82](https://huggingface.co/nicklashansen/tdmpc2/tree/8fb2a82efb3bae96941da440128fe1332e4394fd/metaworld), sha256 `fe10ae90…`, `ed9183b8…`, `929cbf58…` (match the LFS ids) | Metaworld 04be337a (v2 goal-observable, mujoco-py / MuJoCo 2.1), pinned in tdmpc2's first-commit `docker/environment.yaml` | **Yes**, 3 seeds |
| Sample Factory APPO expert, run A of `qgallouedec/basketball-v2` (`best_000030592_15663104_reward_4542.259.pth`, 7k params) | [huggingface.co/qgallouedec/basketball-v2@294a607](https://huggingface.co/qgallouedec/basketball-v2/tree/294a607d64edab2c2b55096e1b7b3dd9a9723646) (file byte-identical at `f37a8fc`), sha256 `86186447…aa3` | qgallouedec/Metaworld@2bf884d, whose basketball env, base env, MuJoCo env and XML equal Farama 04be337a except space dtypes; mujoco-py; 500-step episodes; goal visible. Trained with the JAT (Gallouédec et al. 2024) expert pipeline (`jat` repo `data/envs/metaworld` @aed90d9); the exact policy behind the JAT dataset is not among the published files | **Yes** |
| TD-MPC2 multi-task `mt80-{1M..317M}.pt` | same HF repo, `multitask/` | mt80 includes `mw-basketball` | No (time). Same env and protocol as the single-task runs |
| Other `qgallouedec` basketball runs (C, D, March 2023 GRU run) | same author, see the checkpoint survey notes | 100-step or goal-hidden variants, or a weaker high-variance run | No |
| JAT generalist `jat-project/jat` | HF @911dd74 | v2 fork, 100 steps | No: its own card reports basketball −0.00 expert-normalised, i.e. it fails the task |
| VLA / IL: `lerobot/smolvla_metaworld`, `jadechoghari/smolvla_metaworld`, RLinf π0/π0.5 MetaWorld, `MINT-SJTU/Evo1_MetaWorld` | HF, see checkpoint survey | v3 (metaworld 3.x), pixels | No: 0.5–3.5B image policies, Linux-oriented stacks (EGL, flash-attn, deepspeed); LeRobot and Evo-1 also end the episode at first success, so their own protocol can never observe what happens after the pass |
| DrM, MWM, TACO, ALIX, Meta-World+ / metaworld-algorithms, garage, Minari, ml-jku (L2M/RA-DT), Prompt-DT, CARE/MOORE, MoDem, SB3/CleanRL/SF zoos | — | — | No weights published (DrM weights were promised in an issue and never released; Minari basketball is scripted data; ml-jku released data only) |

## 2. Results

"v2" = the training environment (basketball-v2 at Metaworld 04be337a, emulated, Section 4). "v3" = the
article's metaworld 3.1.2 basketball-v3 unchanged (ball start randomised). `mean` = deterministic action
(TD-MPC2 trainer's eval, SF `--eval_deterministic`), `sample` = TD-MPC2 `evaluate.py` / SF `enjoy.py`
default. Horizon is in policy steps: TD-MPC2 steps are 2 env steps, so 100 = the official 200-env-step
episode and 250 = 500 env steps. Passages are counted per episode on the policy's own `obs[4:7]` trace, the
400 Hz true trace, and the strict 10 mm / monotone rule. "Both pads at first success" is out of the
episodes that succeeded. Simulator warnings: 0 in every run. The GPU was shared with other jobs, so the
secondary conditions (sampled actions, v3) got 30 and 50 episodes per seed instead of 100.

| Policy | Env | Actions | Episodes | Horizon | Final step | Any step | Passages (obs / 400 Hz / 10 mm) | Both pads at first success | Mean steps in zone | Ball gripped at last step | Ball below rim at end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TD-MPC2 mw-basketball-1 | v2 | mean | 100 | 100 | **100** | 100 | **0 / 0 / 0** | 100/100 | 77.0 | 100 | 0 |
| TD-MPC2 mw-basketball-1 | v2 | mean | 100 | 250 | 100 | 100 | 0 / 0 / 0 | 100/100 | 227.0 | 99 | 0 |
| TD-MPC2 mw-basketball-2 | v2 | mean | 100 | 100 | **100** | 100 | **0 / 0 / 0** | 42/100 | 75.4 | 99 | 0 |
| TD-MPC2 mw-basketball-2 | v2 | mean | 100 | 250 | 97 | 100 | 0 / 0 / 0 | 42/100 | 222.3 | 92 | 2 |
| TD-MPC2 mw-basketball-3 | v2 | mean | 100 | 100 | **100** | 100 | **0 / 0 / 0** | 100/100 | 73.0 | 99 | 0 |
| TD-MPC2 mw-basketball-3 | v2 | mean | 100 | 250 | 99 | 100 | 0 / 0 / 0 | 100/100 | 221.7 | 98 | 1 |
| TD-MPC2 mw-basketball-1 | v2 | sample | 30 | 100 | 30 | 30 | 0 / 0 / 0 | 30/30 | 76.9 | 30 | 0 |
| TD-MPC2 mw-basketball-2 | v2 | sample | 30 | 100 | 29 | 30 | 0 / 0 / 0 | 7/30 | 74.9 | 29 | 0 |
| TD-MPC2 mw-basketball-3 | v2 | sample | 30 | 100 | 29 | 30 | 1 / 1 / 1 | 30/30 | 71.2 | 29 | 1 |
| SF APPO expert (run A) | v2 | mean | 100 | 100 | 100 | 100 | 0 / 0 / 0 | 100/100 | 46.5 | 100 | 0 |
| SF APPO expert (run A) | v2 | mean | 100 | 500 | **99** | 100 | **0 / 0 / 0** | 100/100 | 444.4 | 98 | 0 |
| SF APPO expert (run A) | v2 | sample | 100 | 100 | 90 | 90 | 0 / 0 / 0 | 90/90 | 39.7 | 89 | 10 |
| SF APPO expert (run A) | v2 | sample | 100 | 500 | 83 | 90 | 3 / 3 / 3 | 90/90 | 383.2 | 80 | 15 |
| TD-MPC2 mw-basketball-1 | v3 | mean | 50 | 100 | 48 | 48 | 0 / 0 / 0 | 47/48 | 65.9 | 47 | 2 |
| TD-MPC2 mw-basketball-2 | v3 | mean | 50 | 100 | 42 | 44 | 0 / 0 / 0 | 39/44 | 55.1 | 43 | 6 |
| TD-MPC2 mw-basketball-3 | v3 | mean | 50 | 100 | 34 | 39 | 2 / 2 / 1 | 38/39 | 44.1 | 32 | 16 |

All rows are also in `results.csv`, with more columns: any-step over every env sub-step, median first
success, grip fraction in zone, gripper-opening and down-crossing counts.

**What the held ball looks like** (v2, deterministic, steps credited before step 100). The ball centre sits
on average 46 / 45 / 43 mm from the hoop axis (seeds 1/2/3) and 46–47 mm above the rim plane, with both pads
in contact in 99.8% / 91.1% / 98.1% of credited env steps. That is over the rim ring, not over the opening
(rim capsules sit 44–45 mm from the axis), and inside the zone only because the zone extends 80 mm
horizontally. First success comes at median agent step 24 / 25 / 26 and the ball stays credited continuously to step
100 (seed 1: the longest credited run equals all credited steps in every episode). After first success the
ball stays at least 20 mm above the rim plane up to step 100 (lowest 0.274 / 0.269 / 0.272 m). The SF expert is the same:
first success at step 53–56, 444 of 500 steps credited, ball 45 mm off-axis at z ≈ 0.296 at the end, both pads
on in 99.5% of credited steps.

**No-termination variant.** Past the 100-step horizon TD-MPC2 keeps holding. The exceptions are seed 2,
which opened the gripper in 3/100 episodes around agent step 150 and dropped the ball 89 mm from the axis
(outside the rim; one ball was regrasped and lifted again), and seed 3, which dropped one ball 90 mm from
the axis around step 120. None went through.

**Accidental passages, all after credit and all scored as failures by final-step rules:**
- SF sampled actions, episodes 24, 60 and 75. The parked ball loses two-pad contact while sampled gripper
  commands go negative. It rolls off the rim toward the centre and crosses the rim plane 1–4 mm from the
  axis.
- TD-MPC2 seed 3 with sampled actions, 1/30: credited at step 31, through at step 45.
- TD-MPC2 seed 3 in v3, episodes 16 and 45. The commands are erratic and out of distribution, the ball sits
  unheld on the rim and drops in (5–6 mm from the axis).

**v3 (article's environment) is a transfer test.** The weights never saw a randomised ball start. Every
episode that never succeeded started the ball 74–135 mm from the training start (0, 0.6); the mean over all
starts was 83 mm. They never succeeded in 2 / 6 / 11 of 50 episodes. Where they did succeed, they behaved as in
v2: held, 0 passages for seeds 1 and 2.

## 3. Method

**Environment.** metaworld 3.1.2 ships only v3 classes (`metaworld/envs/` has `sawyer_basketball_v3.py`, no v2
file; no mujoco-py). The original v2 code needs mujoco-py, which does not build on native Windows. So
`v2shim.BasketballV2` subclasses the 3.1.2 `SawyerBasketballEnvV3` and restores every v2 behaviour that the
port changed (Section 4), on MuJoCo 3.3.0 in a separate venv (`<data>\envs\tdmpc2`: Python 3.11,
torch 2.5.1+cu124, metaworld 3.1.2, mujoco 3.3.0, gymnasium 1.4.0). The project `.venv` was not touched.

**TD-MPC2 conventions** (`run_tdmpc2.py`, `run_batched.py`): agent code from the release commit 58a95e4 (the
checkpoints' metadata date is 2023-06-03, before any later refactor); weights loaded with
`torch.load(weights_only=True)`; goal-observable v2 env built exactly like `create_observable_goal_envs()`
then `_freeze_rand_vec = False`; `MetaWorldWrapper` (reset, then one discarded zero-action step; action
repeat 2; `info` from the second sub-step; float32), `Timeout(100)`, `TensorWrapper`. Planning: 6 MPPI
iterations, 512 samples, 64 elites, 24 policy trajectories, horizon 3. `eval_mode=True` (mean action) is the
training-time evaluation that produced the published curves; `evaluate.py` calls `act()` without
`eval_mode`, i.e. with sampled actions, so both were run. Throughput forced batching:
`batched_plan.py` vectorises `plan()` over 50 lockstep environments and reproduces the release planner to
float32 rounding (`test_batched_plan.py`: 21 of 24 calls identical, worst difference 1.3e-5). Each of the 50
environment instances plays two episodes in sequence, so the stale frame-stack at reset matches
`evaluate.py`. Layouts: one v2 reset draw (`np.random.uniform`, rejection loop) per episode from numpy's
global stream seeded with 1, the same 100 layouts for all three seeds. Episodes ran 250 agent steps (500 env
steps + the zero step, the full v2 horizon); the agent has no clock, so the first 100 steps are exactly the
standard protocol and the rest is the no-termination variant.

**Sample Factory conventions** (`run_sf.py`): the fork's `metaworld.Basketball` wrapper (`set_task`, which
resets, then goal made visible and reset again; actions clipped to [−1, 1]; `TimeLimit(500)`), and Sample
Factory 2.0.x inference read from `config.json` @294a607: observation normaliser clipped at ±5, MLP 39-64-64
tanh, linear action mean, learned log-std (`[-1.57, -1.07, -0.95, -1.77]`). Deterministic (mean) and
stochastic (the `enjoy.py` default) rollouts, 100 episodes each, 500 steps. The checkpoint pickles a numpy
1.x scalar, so `weights_only=True` loading allowlists exactly `numpy.core.multiarray.scalar` and `np.dtype`.

**Measurements** (`v2shim.py`, `run_tdmpc2.episode_summary`):
- *Final-step* success: `info['success']` at the last step of the horizon (TD-MPC2's protocol at step 100).
  *Any-step*: at any step the policy sees (agent steps for TD-MPC2, whose wrapper reports the second
  sub-step; every env step is also logged and gives the same counts).
- *Basket passage*: ball centre crosses z = 0.249 m downward within 34 mm of the hoop axis (hoop xy read
  from `hooplink` after reset; crossing point interpolated), having been above 0.290 m before, and reaches
  z < 0.208 m before rising back above the rim plane. Checked on two traces: the per-env-step `obs[4:7]`
  (the policy's own view) and the true ball position from `qpos` after every 2.5 ms physics substep. A 10 mm,
  strictly-descending variant (the project's `basket_event.py` rule) is also reported.
- *Grip at first success*: both finger pads have positive normal contact force on the ball at the env step of
  first success, as `SawyerXYZEnv.touching_object` computes it.
- *Zone time*: steps with `info['success'] = 1`.

## 4. Compatibility: v2 vs v3, and residual risk

Diffed Farama Metaworld at 04be337a (TD-MPC2's pin) against the installed 3.1.2, files `sawyer_basketball_v2.py`
vs `envs/sawyer_basketball_v3.py`, `sawyer_xyz_env.py`, `mujoco_env.py`, `reward_utils.py` and every XML/mesh
the basketball scene loads, plus the history of each change.

| Item | v2 at 04be337a (training env) | metaworld 3.1.2 (v3) | Shim |
|---|---|---|---|
| Observation layout | 39-d: hand xyz, gripper, ball xyz + quat, 7 zero pad, previous 18, goal xyz | same | same |
| Success / reward | `obj_to_target <= 0.08`, target = hoop site with z forced to 0.3, z error ×2; reward identical | identical (`reward_function_version='v2'` default); `reward_utils` and caging reward differ only in typing | v3 code used |
| Meshes, hoop/ball XML, scene, solver options, arm XML | — | byte-identical except CRLF in the scene file and, in `xyz_base.xml`, one added camera and one moved camera (no physics effect) | v2 files used |
| **Body order in `sawyer_basketball.xml`** | ball declared before the arm, so `_set_obj_xyz` (`qpos[9:12]`) writes arm joints j2–j4 and never moves the ball: **the ball always starts at (0, 0.6, 0.03)** and the arm starts bent away (hand near x ≈ −0.45) | fixed in [Metaworld PR #476](https://github.com/Farama-Foundation/Metaworld/pull/476) (commit 6846120, 2024-04-29): ball randomised | v2 XML from 04be337a |
| Mocap weld | eq_data relpose identity (MuJoCo 2.1 had no torque scale) | relquat −1, `torquescale` 5, tuned during the MuJoCo 3 port ([PR #493](https://github.com/Farama-Foundation/Metaworld/pull/493): 3.75 → 4 → 5 → 8.2 → 5) because MuJoCo 3 with the old values "appear[ed] to be broken" | v3 value (see calibration) |
| Gripper observation `obs[3]` | distance between `rightEndEffector`/`leftEndEffector` sites | distance between `rightclaw`/`leftclaw` bodies (changed in the 2023 mujoco-bindings port 19411bd) | v2 sites |
| Observation timing | mujoco-py `sim.step` leaves kinematics, contacts and forces at the start of the last substep | `mj_forward` after stepping | v2 (no forward) |
| Observation clipping | none | clipped to the observation space | none |
| Reset | one `reset_model`; frame-stack not refreshed (prev frame = last frame of previous episode) | `reset_model` runs twice; prev frame set to current | v2 |
| Simulator warnings | mujoco-py raises; env freezes with success False | MuJoCo 3 records them | v2 behaviour; 0 warnings occurred |

**Calibration of the shim.**
1. *Scripted expert*: v2's own `test_scripted_policies.py` at 04be337a requires the basketball-v2 expert to
   succeed ≥ 98% (≥ 96% with 10% action noise). In the shim it succeeded 100/100 (100/100 with noise), with
   0 passages. With the literal MuJoCo-2.1 weld values it fell to 16/50 because the hand flips (mean
   hand–mocap angle 21°), so those values do not reproduce v2 on MuJoCo 3.
2. *Reset states vs real v2 recordings*: the JAT basketball dataset was recorded in the original mujoco-py
   env. In its 20 test episodes the ball starts at (0, 0.6, 0.0299) every time and the hand at
   x −0.49…−0.40, y 0.82…0.86, z 0.27…0.33. The shim's 100 resets: ball (0, 0.6, 0.0299) every time, hand
   x −0.50…−0.40, y 0.80…0.85, z 0.26…0.31; first-step hand displacement 0.031 m vs 0.033 m.
3. *Return of the SF expert*: its model card reports 4555 ± 18 over 10 stochastic episodes in the original
   env (training "best" 4542). The shim gives 4558 ± 61 over the 83 stochastic episodes held to the end
   (3976 ± 1441 over all 100, because 10 sampled episodes never grasp), and 4574 ± 41 deterministic.

**Residual risk.** The physics engine is MuJoCo 3.3.0, not 2.1.0. Contact, solver and weld details differ
and the weld was matched by Farama's tuning, not derived. The checks above show reset geometry, expert
success and expert return reproduced closely, but not trajectories bit for bit; small differences in how
firmly a ball is held could change rare events such as a ball slipping out. The conclusions below rest on
qualitative behaviour that is large compared with these differences (the ball is held with both pads for
hundreds of steps and never descends). The v3 runs show what the same weights do in the article's own
environment, where the ball start is randomised; that is out of the policies' training distribution.

## 5. How the field scores Meta-World success

Compiled by a survey sub-agent from clones pinned to the SHAs shown and from paper sources; the rows marked ✓
were re-read by me in the pinned code or paper text.

| Work | Protocol | Horizon, termination | Env | Evidence (quote) |
|---|---|---|---|---|
| TD-MPC2 (Hansen et al., ICLR 2024) ✓ | **final step** | 100 steps × action repeat 2 = 200 env steps; no termination | v2 goal-observable | Paper (arXiv 2310.16828 source, appendix): "we only consider an episode successful if the final step of an episode is successful. This is a stricter definition of success than used in some of the related literature, which e.g. may consider an episode successful if success is achieved at any step". Code: [online_trainer.py#L44](https://github.com/nicklashansen/tdmpc2/blob/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/tdmpc2/trainer/online_trainer.py#L44) and [evaluate.py#L87](https://github.com/nicklashansen/tdmpc2/blob/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/tdmpc2/evaluate.py#L87) `ep_successes.append(info['success'])` after `while not done`; same at the release commit b67b21c |
| MoDem (Hansen et al., ICLR 2023) ✓ | **final step** (paper silent) | 100 × 2 = 200; no termination | v2 goal-observable | [train.py#L31-L50](https://github.com/facebookresearch/modem/blob/6cee94def92b910a3fe122a10dcec1330c3519c3/train.py#L31-L50): `episode_successes.append(info.get("success", 0))` after the loop |
| L2M (Schmied et al., NeurIPS 2023; ml-jku) | final step (code reading, medium confidence) | 200 | v2 via Continual World | [custom_eval_callback.py#L298-L303](https://github.com/ml-jku/L2M/blob/0a4747b9f6d71721b22a59e351194bb15597bfde/src/callbacks/custom_eval_callback.py#L298-L303): `if locals_["done"]: maybe_is_success = info.get("is_success") or info.get("success")` |
| garage (rlworkgroup) ✓ | **any step** | 500; no termination | v2 | [_functions.py#L257-L258](https://github.com/rlworkgroup/garage/blob/2d594803636e341660cab0e81343abbe9a325353/src/garage/_functions.py#L257-L258): `success.append(float(eps.env_infos['success'].any()))` |
| Meta-World paper (Yu et al., CoRL 2019; arXiv v2) | undetermined in text; experiments ran in garage (any step) | 150 (v1) / 500 (v2) | v1/v2 | Defines a per-state indicator only; tables report "average maximum success rate" (arXiv 1910.10897v2 p.12) |
| Farama metaworld 3.x `evaluation()` and docs | **any step, by terminating at first success** | 500 | v3 | [evaluation.md#L21](https://github.com/Farama-Foundation/Metaworld/blob/73c6feed5eda4c5269088e914692e8f295c374e2/docs/evaluation/evaluation.md#L21): "succeeded if the success flag is `1` at any point during the episode, not just at the end"; [evaluation.py#L48-L82](https://github.com/Farama-Foundation/Metaworld/blob/73c6feed5eda4c5269088e914692e8f295c374e2/metaworld/evaluation.py#L48-L82) `toggle_terminate_on_success` |
| Meta-World+ (McLean et al., NeurIPS 2025 D&B) / rainx0r/metaworld-algorithms | any step / early termination (via the Farama helper); paper silent | 500; 50 episodes per task | v3 | [envs/metaworld.py#L108-L111](https://github.com/rainx0r/metaworld-algorithms/blob/30c9991f5e1e6e119d3f98266add3828390a038e/metaworld_algorithms/envs/metaworld.py#L108-L111) |
| DP3 (Ze et al., RSS 2024) ✓ | **any step**, but only the infos that reach the runner (the last `n_obs_steps` of each action chunk); top-5 checkpoint average | 200 env steps; no termination; 20 episodes | v2 goal-observable, vendored mujoco-py Meta-World **with the pre-fix basketball XML** | [metaworld_runner.py#L96-L103](https://github.com/YanjieZe/3D-Diffusion-Policy/blob/47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97/3D-Diffusion-Policy/diffusion_policy_3d/env_runner/metaworld_runner.py#L96-L103): `is_success = is_success or max(info['success'])` |
| MWM (Seo et al., CoRL 2022) ✓ | **any step** | 250 × 2 = 500 | v2 goal-observable, pixels | [train.py#L117-L122](https://github.com/younggyoseo/MWM/blob/8394788bf4dcdc94c8b8ad1afb6ee36741716620/mwm/train.py#L117-L122): `success = float(np.sum(ep["success"]) >= 1.0)` |
| DrM (Xu et al., ICLR 2024) ✓ | **any step** | 250 × 2 = 500 | v2 goal-observable, pixels | [train_mw.py#L139-L147](https://github.com/XuGW-Kevin/DrM/blob/989732d68d3eed986ddfc9809909a3c3171ca049/train_mw.py#L139-L147): `episode_sr = episode_sr or time_step.success` |
| LeRobot Meta-World (SmolVLA ecosystem) | **any step + early termination** | 500 | v3, pixels | [metaworld.py#L254-L258](https://github.com/huggingface/lerobot/blob/2dbf5ef70c8e3c0faa3eac9b063176510dd9d8ac/src/lerobot/sim/integrations/metaworld.py#L254-L258): `terminated = done or is_success` |
| RLinf (π0/π0.5 + PPO) | any step (`success_once`) | **100 env steps**; no early stop | v3 | [metaworld_env.py#L223-L227](https://github.com/RLinf/RLinf/blob/2596b45d517a85230add0882ef70e70509d5e0a8/rlinf/envs/sim/metaworld/metaworld_env.py#L223-L227): `self.success_once = self.success_once \| terminations` |
| Evo-1 | any step + early termination | **400** | v3 | [mt50_evo1_client_prompt.py#L388-L403](https://github.com/MINT-SJTU/Evo-1/blob/2e245dc80eec6a6a2d6a7a3ad7d1540c9aaef937/MetaWorld_evaluation/mt50_evo1_client_prompt.py#L388-L403) |
| JAT (Gallouédec et al., 2024) | no success metric: expert-normalised return | 100 | v2 fork | [eval_jat.py#L82-L108](https://github.com/huggingface/jat/blob/2e1ac33216adf48910bb6bc3bbb27bf9a94132aa/scripts/eval_jat.py#L82-L108) |

No surveyed codebase averages success over steps. Horizons range from 100 to 500 env steps and checkpoint
selection varies (best-so-far, top-5 average, final), independently of the any/final choice.

**Reported Basketball success, to show the stakes**

| Source | Number | Protocol |
|---|---|---|
| TD-MPC2, `results/tdmpc2/mw-basketball.csv` ✓ (rows at 2.0M, 2.0M, 1.9M steps) | 1.0, 1.0, 1.0 → **100%** | final step at 200 env steps, 3 seeds × 10 episodes |
| Same file set, baselines run by the TD-MPC2 authors | TD-MPC 80%, SAC 56.7%, DreamerV3 63.3% | stated as final step; not verifiable from their code |
| DP3 paper, per-task appendix table ✓ | **DP3 98 ± 2, Diffusion Policy 85 ± 6**, scripted expert 100 | any step (subsampled), 200 env steps, top-5 checkpoint average, 3 seeds × 20 episodes |
| L2M appendix, SAC expert basketball-v2 ✓ | 0.9 | final step at 200 |
| JAT model card | −0.00 expert-normalised | return |

The protocols are mixed. TD-MPC2's 100% and DP3's 98% look alike but measure different behaviour: under
TD-MPC2's rule a dunked ball counts as a failure, under DP3's it counts the same as a held one.

## 6. Implications for the article

1. **The open question in "What did someone else's robot do?" can now be answered, with caveats.** The
   article says the experiment "leaves open whether a robot optimizing reward would discover the same
   behaviour" and that it couldn't infer how the archive's final model would play. Two independently trained,
   published reward-optimising policies (TD-MPC2, model-based RL; Sample Factory APPO, model-free RL), run
   under their own conventions, both learned controller A's behaviour: grasp, carry, park the ball about
   45 mm off the hoop axis and about 46 mm above the rim plane, keep both pads on it, and almost never open
   the gripper. Under their own deterministic settings there were no basket passages in any of the 400
   episodes (Section 2). Suggested
   wording: "We also ran the published Basketball checkpoints of two reward-trained agents, TD-MPC2's three
   released seeds and a Sample Factory expert, on 100 layouts each under their authors' conventions. They
   scored like A: the ball was gripped and parked above the rim until the episode ended, and it never went
   through the hoop."
2. **Say which Basketball those policies (and most published numbers) come from.** Until Metaworld PR #476
   (April 2024) basketball-v2 declared the ball before the arm, so the reset wrote the sampled ball position
   into three arm joints: the ball always started at (0, 0.6, 0.03) and the arm started bent away. I confirmed
   this in the article's own source: all 10,000 episodes of the ml-jku `2M/basketball-v2.npz` archive start
   with the ball at (0, 0.6, 0.0299) and the hand at x −0.49…−0.39 (the L2M README pins Metaworld 18118a2,
   June 2022, which has the old XML). TD-MPC2 (04be337a), the Sample Factory experts (fork of a98086a) and DP3
   (vendored mujoco-py Meta-World) all used that XML too. The article's own runs use v3 with a randomised ball. One
   sentence in the archive paragraph ("In that version the ball always started in the same place; a scene-file
   bug fixed in 2024") would keep a reader from comparing unlike tasks.
3. **"Meta-World counts a pass if the robot succeeds at any step" needs a qualifier.** It is true of
   Farama's evaluation helper, Meta-World+, garage, MWM, DrM, DP3 and the VLA stacks, but TD-MPC2 states the
   opposite rule ("we only consider an episode successful if the final step of an episode is successful") and
   MoDem's code does the same. So the "tempting fix" in "Who has the cube?" is not hypothetical: it is how one
   of the most-cited Basketball numbers (TD-MPC2, 100%) was scored, and the released TD-MPC2 checkpoints are
   exactly the holders that rule rewards.
4. **Published numbers mix protocols.** Final-step (TD-MPC2, MoDem, likely L2M) penalises a dunk; any-step
   (everything else surveyed) is indifferent to it; horizons run from 100 to 500 env steps and checkpoint
   selection differs. Basketball rates are not comparable across these papers, and neither rule can tell a
   held ball from a dunk without a second event, which supports the article's closing proposal.
5. **When a published policy did put the ball through, the final-step rule scored it as a failure.** The
   SF expert with its default sampled actions loosened its grip in 3 of 100 episodes after passing; the
   parked ball rolled off the rim and fell through the opening within 1–4 mm of the axis. All three were
   any-step successes and final-step failures. TD-MPC2 seed 3 in the v3 environment (out of distribution for
   it) did the same in 2 of 50. These are accidents, not dunks the policies were trained for, but they are a
   concrete published-policy example of the article's claim that final-step scoring penalises the basket.
6. **Caveats to carry into the article.** Two policy families, not a census; v2 physics emulated on MuJoCo 3
   (Section 4); TD-MPC2's checkpoints were trained on a fixed ball start, so the v3 numbers are a transfer
   test, not their benchmark score; nothing here measures what the VLA checkpoints do, and LeRobot and Evo-1
   end episodes at first success, so their own logs cannot show it either.

## Files

In this folder:
- `v2shim.py`: basketball-v2 (Metaworld 04be337a semantics) on metaworld 3.1.2 / MuJoCo 3.3, the v3 control,
  the goal-observable constructor, pad-force and passage detectors.
- `run_tdmpc2.py`: single-environment TD-MPC2 runner (reference implementation of the protocol; used for the smoke test).
- `batched_plan.py`, `test_batched_plan.py`: release planner vectorised over environments, and its equivalence test.
- `run_batched.py`: the TD-MPC2 runs reported above. `run_sf.py`: the Sample Factory runs.
- `summarize.py` → `results.csv` (every condition and horizon, more columns than the tables here).

Outside the project (not deleted, so the numbers can be re-derived):
- `<data>\runs\{main,sample,v3,sf}\`: per-episode JSONL summaries and NPZ traces (observations,
  400 Hz ball positions, success, pad contact, actions, hoop position); `runs\logs\` has the console logs and
  the planner-test output.
- `<data>\downloads\mljku\basketball-v2.npz`: the article's archive at the cited revision (used
  for the fixed-ball-start check in Section 6).
- `<data>\downloads\tdmpc2\` (checkpoints, repo clone, release-commit export),
  `<data>\downloads\sf\` (expert checkpoint, config), `<data>\downloads\metaworld\`
  (Metaworld clone), `<data>\envs\v2assets-04be337\` (v2 MJCF used by the shim),
  `<data>\envs\tdmpc2\` (venv), `<data>\downloads\protocol-survey\` and
  `ckpt-survey\` (pinned clones and paper text behind Sections 1 and 5).

Reproduce (from this folder, with `<data>\envs\tdmpc2\Scripts\python.exe -I`):
`run_batched.py --ckpt 1 2 3 --n-envs 50 --rounds 2 --steps 250 --tag main`;
`... --rounds 1 --steps 100 --eval-mode sample --tag sample`; `... --env v3 --rounds 1 --steps 250 --tag v3`;
`run_sf.py --mode det` and `--mode sample`; then `summarize.py <data>/runs/main ... sf`.
