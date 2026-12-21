# Gymnasium-Robotics: new checker problems (bug hunt, 18 Dec 2026)

**Scope.** Fetch, Shadow Hand Manipulate (Block, Egg, Pen, Touch variants), Adroit Hand, FrankaKitchen beyond the kettle, and the Minari/D4RL datasets built on them.
**Version.** gymnasium-robotics 1.4.2, mujoco 3.3.0, gymnasium 1.4.0. I checked that the code paths below are unchanged in v1.4.3 and on `main` (600a0b4, 8 Dec 2026).
**Method.** Each claim was reproduced in simulation with the scripts in `repro/`, scored through the env's own `step()` or `_is_success`. Every number below comes from those runs, and the raw outputs are in `data/`.

## Ranked findings

| # | Finding | Task(s) | Severity | Confidence | Novelty |
|---|---|---|---|---|---|
| 1 | The Shadow Hand rotation check scores the goal orientation itself as a failure. About 8% of Pen goals are unreachable, and 17–44% of Block/Egg episodes reject the shortest rotation onto the goal. | HandManipulatePen*, Block*, Egg*: all 27 variants incl. touch sensors, sparse and dense (54 v1 IDs) and the mujoco-py v0 IDs (shared base class) | High (Pen), Medium (Block/Egg) | High | NEW-QUANTIFICATION of open issue #359 |
| 2 | FrankaKitchen credits "slide cabinet" once the door is 7.1 cm open, against a 37 cm goal. Human demos stopped at first credit stay credited with the door 3–17 cm open (median 7 cm). | FrankaKitchen-v1, D4RL/Minari kitchen-partial/complete | Medium | High | NEW |
| 3 | FetchSlide's goal region is not "outside of the robot's reach", as the paper and docstring state: the blocked gripper itself can be driven onto 48% of sampled goals. | FetchSlide(-Dense)-v1/v4 | Low–Medium | High for the geometry; I did not run a pushing policy myself | NEW-QUANTIFICATION of a remark in PR #348 |

I checked several other candidates and do not report them (§4), because they are already documented or too small to matter.

---

## Finding 1: the Shadow Hand rotation check depends on quaternion sign, so correct poses fail

**Claim.** The rotation error in every Shadow Hand manipulate env is computed as `2·arccos(w)` of the quaternion difference, with no `abs()`. An object at exactly the goal orientation therefore scores a 2π error, and fails, whenever its quaternion has the opposite sign to the goal's.
- **Pen.** The "ignore z rotation" branch round-trips the achieved quaternion through Euler angles, which fixes its sign independently of the goal's. As a result, **8.0–8.2% of sampled Pen goals cannot be achieved at all**: the pen placed exactly on the goal pose is scored a failure.
- **Block and Egg.** The verdict depends on which way round the object was turned. **The shortest rotation onto the goal is scored a failure in 25% (RotateZ), 44% (RotateParallel), 18% (RotateXYZ) and 17% (Full) of Block episodes, and 17–18% of Egg episodes.**

**Why it matters.** These are the standard multi-goal/HER dexterous benchmarks: Plappert et al. 2018 and the HER follow-ups that report HandManipulate* success rates.
- The same line has been in the code since the original OpenAI Gym commit (openai/gym #912, 26 Feb 2018; `manipulate.py:112` there too). Published HandManipulate numbers obtained with OpenAI Gym or Gymnasium-Robotics were therefore measured with it.
- **Pen.** Any policy's sparse success rate on `HandManipulatePenRotate` is capped near 92%. Reported Pen success rates are, in effect, measured on a scale whose top is about 0.92.
- **Pen, dense variant.** The rotational term is at its global worst (d_rot = 2π) exactly at those goals. The dense reward pushes the hand away from them.
- **Pen, HER.** HER relabels with poses the pen actually reached. The same Euler round trip can score those relabelled "successes" as failures too. I did not measure the rate for relabelled goals.
- **Block and Egg.** A policy that turns the block the short way onto the goal is marked as failing in a quarter (RotateZ) to almost half (Parallel) of episodes. It must instead turn the long way or add a full extra turn.
  - In RotateZ the shortest rejected rotation is only 6°.
  - The median rejected shortest rotation is 124° (RotateZ) to 157° (Full).
  - So this is not a corner case at 180°, as issue #359 frames it.
- **Cross-framework comparison.** Published success rates are not comparable with frameworks that use a sign-invariant angle. IsaacGymEnvs' Shadow Hand, for example, uses `2·asin(‖q_vec‖)` (`isaacgymenvs/tasks/shadow_hand.py:763`).

**Evidence (gymnasium-robotics 1.4.2).**
- **The code.**
  - `envs/shadow_dexterous_hand/manipulate.py:111-113`: `quat_diff = quat_mul(quat_a, quat_conjugate(quat_b)); angle_diff = 2 * np.arccos(np.clip(quat_diff[..., 0], -1.0, 1.0))`.
  - `manipulate.py:100-108`: the Pen's `ignore_z_target_rotation` branch does `quat2euler`, then `euler_a[2] = euler_b[2]`, then `euler2quat`. `euler2quat` (`utils/rotations.py:140-159`) returns whichever sign its formula gives, not the goal's.
  - `manipulate.py:144-147`: the achieved goal is the raw free-joint `qpos` quaternion. MuJoCo integrates it continuously and never canonicalises its sign.
  - `manipulate.py:251-279`: goal quaternions are sampled with w ≥ 0 in the z and xyz modes; the parallel mode composes with fixed quaternions.
  - `robot_env.py:144`: `info["is_success"] = self._is_success(...)`, which is the function that gets this wrong.
  - `manipulate_pen.py:229-232`: `ignore_z_target_rotation=True`.
- **Sampling, 2,000 seeds per env** (`data/hand_rotation_sign_summary.csv`, per-seed rows in `data/hand_rotation_sign_per_seed.csv`):

  | Env | Exact goal pose rejected | Shortest rotation onto the goal rejected |
  |---|---|---|
  | HandManipulateBlockRotateZ-v1 | 0 | 501 (25.1%) |
  | HandManipulateBlockRotateParallel-v1 | 0 | 888 (44.4%) |
  | HandManipulateBlockRotateXYZ-v1 | 0 | 359 (18.0%) |
  | HandManipulateBlock-v1 (Full) | 0 | 348 (17.4%) |
  | HandManipulateEggRotate-v1 | 0 | 357 (17.9%) |
  | HandManipulateEgg-v1 | 0 | 343 (17.2%) |
  | HandManipulatePenRotate-v1 | **163 (8.2%)** | 163 (8.2%) |
  | HandManipulatePen-v1 | **160 (8.0%)** | 160 (8.0%) |
  | HandManipulatePenRotate_BooleanTouchSensors-v1 | **163 (8.2%)** | 163 (8.2%) |

  All rejected cases have env d_rot = 6.28 rad at the goal orientation.
- **The Pen goals are unreachable, not merely missed at one point** (`repro/pen_neighbourhood.py`, `data/pen_neighbourhood.csv`). For every goal whose exact pose is rejected, I sampled 300 poses within 0.09 rad of the goal, each with an arbitrary spin about the pen axis.
  - PenRotate: **0 of 9,300** nearby poses credited (31/31 rejected goals fully unreachable).
  - Pen (Full): 190 of 8,400 credited; 23/28 goals fully unreachable.
  - Control, the other goals: 94% of nearby poses are credited, and 100% of pure spins about the pen axis are credited. The ignore-z logic itself works; only the sign is wrong.
- **MuJoCo physics** (`repro/hand_rotation_sign.py` part B, `data/hand_rotation_sign_physics.txt`). Gravity, object contacts and object joint damping are switched off; the block is spun by `mj_step` and then scored by `env.step(zeros)`.
  - BlockRotateZ seed 5, rotated +90.3° onto the goal: true orientation error 0.000°, `is_success=0`, reward −1.
  - The same block rotated −269.7° onto the same goal: error 0.000°, `is_success=1`, reward 0.
  - HandManipulatePen-v1 seed 7, pen written exactly onto the goal pose (0.00 mm, 0.000°): `d_rot=6.283`, `is_success=0`.
  - Seed 0, same placement: `is_success=1`.
- **Figures.**
  - `figures/fig1_hand_block_same_pose_two_verdicts.png`: identical frames, opposite verdicts.
  - `figures/fig2_hand_pen_exact_goal_rejected.png`.

**Reproduce.**
```
PY="<project>/gym-audit/.venv/Scripts/python.exe"
cd discover/gymrobotics/repro
$PY hand_rotation_sign.py 2000 ../data   # ~6 min; table + physics demo + frames
$PY pen_neighbourhood.py 400 300 ../data/pen_neighbourhood.csv
```

**Design intent.** The code contradicts the stated success criterion, so this is not a design choice.
- Plappert et al. 2018, §1.2, Block and Egg: "the difference in rotation is less than 0.1 rad".
- Plappert et al. 2018, §1.2, Pen: "the difference in rotation, ignoring the z axis, is less than 0.1 rad". Footnote 6 says the z axis runs along the pen's body.
- The env docstring (`manipulate_block.py:160-161`) uses "the theta angle of the 3D axis angle representation". That angle is ≤ π and sign-free.
- `rotations.py:72-78` itself warns that quaternions are "ambiguous" and that conversions "can result in mismatches".

**Novelty.** Classification: **NEW-QUANTIFICATION**.
- **What is already documented.**
  - Gymnasium-Robotics issue **#359** (2 Nov 2026, open) and PR **#360** (open, unmerged in v1.4.3) report the sign bug with a constructed q/−q pair, describe it as affecting "a goal at 180 degrees", and propose `abs(w)`.
  - PR #338 (open) fixes a different Pen bug: batched indexing in the same ignore-z branch.
- **What is not in either.**
  - The Pen mechanism: the Euler round trip makes the *identical* quaternion fail.
  - The rate of unreachable Pen goals.
  - The rates for Block and Egg, including rotations as small as 6°.
  - The path dependence: the same pose passes or fails depending on which way it was turned.
  - The consequence for published numbers.

  No paper or forum post found (log in §5).

**Fix.** `angle_diff = 2*np.arccos(np.clip(np.abs(quat_diff[...,0]), -1, 1))`, i.e. PR #360. It fixes both mechanisms. Because it changes the success definition, it needs a version bump.

---

## Finding 2: FrankaKitchen credits a slide cabinet opened 7 cm (goal 37 cm)

**Claim.** Every kitchen subtask is credited when the task joints are within a joint-space norm of 0.3 of the goal. That tolerance is the same number whether the joint is in metres or radians.
- **Slide cabinet.** It is a prismatic joint in metres, so the door counts as "open" once it has slid **7.1 cm of the 37 cm goal (19%)**.
- **Human demos stopped at first credit.** In 43 human demonstrations from the Minari datasets (19 complete-v2, 24 partial-v2), I replayed the demo up to the step where the cabinet is first credited, then sent zero actions for 3.2 s. The cabinet ended **3.0–17.0 cm** open (median 6.9 cm; 41 of 43 under 10 cm) and was credited in **43/43** episodes. The unmodified demos open it 30.8–44.5 cm (median 37.2 cm).
- **Microwave and burner knobs.** These have a credit *window*, not a threshold. Opening the microwave past 60° (its range is 120°), or turning a burner knob past 67–70° (its range is 90°), leaves the window.

**Why it matters.**
- **Who uses it.** D4RL `kitchen-partial` and `kitchen-complete` (and Minari `D4RL/kitchen/partial-v2` and `complete-v2`) include "slide cabinet" as one of the four scored subtasks. These are among the most-reported offline-RL and skill-learning benchmarks: IQL, CQL, Diffusion-QL, SPiRL, RPL and others. Each subtask is 25 of the 100 normalised points.
- **Evaluation.** In the default eval env (`remove_task_when_completed=True`), the credit is sticky. A policy that only nudges the slide door 7 cm earns the same 25 points as one that opens it.
- **Offline training.** The Minari datasets were generated with `remove_task_when_completed=False` (dataset `env_spec`). Their stored per-step reward therefore pays 1 for every step the door is anywhere beyond 7.1 cm. Offline RL trained on them has no incentive to open the door further.
- **Reading published numbers.** A "slide cabinet" success in a published kitchen score establishes only that the door moved at least 7 cm. It does not establish that the cabinet was opened.
- **Other subtasks, in physical units, for comparison** (`data/kitchen_threshold_summary.csv`; site = handle or knob site):

  | Subtask | Joint (range) | Goal | Credited interval | First credit as share of the goal motion | Handle movement at first credit / at goal |
  |---|---|---|---|---|---|
  | slide cabinet | `slide_cabinet` slide (0–0.44 m) | 0.37 m | 0.071–0.44 m | **19%** | **7.1 cm / 37.0 cm** |
  | microwave | `microwave` hinge (−120°–0°) | −43° | −60° to −26° | 60% | 21.9 cm / 35.7 cm |
  | hinge cabinet | `right_hinge_cabinet` (0–90°) | 83° | 66°–90° | 79% | 35.8 cm / 43.5 cm |
  | light switch | `light_switch` (−40°–0°) + coupled slide | −39.5° | −40° to −22.4° | 57% | 3.2 cm / 5.5 cm |
  | bottom burner | `knob_Joint_2` (−90°–0°) + coupled slide | −50° | −67° to −33° | 66% | knob rotation 33° / 50° |
  | top burner | `knob_Joint_4` (−90°–0°) + coupled slide | −53° | −70° to −36° | 68% | knob rotation 36° / 53° |

**Evidence (1.4.2).**
- **The code and assets.**
  - `envs/franka_kitchen/kitchen_env.py:31,40,45`: index 19 → `slide_cabinet`, goal `0.37`, `BONUS_THRESH = 0.3`.
  - `kitchen_env.py:363-366`: `complete = np.linalg.norm(achieved - desired) < BONUS_THRESH`.
  - `kitchen_env.py:405-410`: a completed task is removed and stays credited.
  - `assets/kitchen_franka/kitchen_assets/item_assets/slidecabinet_chain.xml:15`: `type="slide" range="0 .44"`.
  - `microwave_chain.xml:14`: range −2.094–0.
  - `oven_chain.xml:51,81,103`: knob and switch ranges.
  - `oven_asset.xml:41-45`: knob/burner and switch/light couplings.
- **Threshold sweep** (`repro/kitchen_thresholds.py`; every point scored by `env.step(zeros)` reading `info["step_task_completions"]`): `data/kitchen_threshold_sweep.csv` (2,646 rows) and the summary table above.
- **Human demos stopped at first credit** (`repro/kitchen_stop_at_credit.py`, `data/kitchen_stop_at_credit_slide_cabinet.csv`, `data/kitchen_stop_at_credit_stdout.txt`).
  - 44 demos attempted: the first 19 complete-v2 and the first 25 partial-v2 episodes that credit the cabinet.
  - Replay is faithful for 43. The stored and re-simulated cabinet positions differ by a median of 1.6 mm (max 18 mm) over the whole episode.
  - The 44th, partial-v2 `episode_0`, does not start from the standard reset; its replay diverges (34 cm) and it is excluded.
  - In 39 of the 43, the replay credits the cabinet on the same step as the dataset. In the other 2 the credit arrives a few steps into the zero-action hold.
  - Stopped episodes: **43/43 credited**. Opening at the stop: 6.4–10.6 cm (median 8.4 cm). After 40 zero-action steps (3.2 s): 3.0–17.0 cm (median 6.9 cm).
  - Two episodes drifted to 13 and 17 cm, because the zero action does not hold the arm still (#273).
  - Unmodified demos: 30.8–44.5 cm, median 37.2 cm.
  - Frame: `figures/fig3_kitchen_slide_cabinet_6cm_credited.png`. In complete-v2 episode 0, the door left about 6 cm open earns the same credit as the 40 cm opening at the end of the demo.
- **The datasets themselves are clean on this point** (`repro/kitchen_minari_credit.py`, `data/kitchen_minari_credit_per_episode.csv`). In all 404 human episodes where the slide cabinet is credited (complete-v2 and partial-v2), the human went on to open it at least 75% of the goal, median 105%. The problem is the incentive and the evaluation, not the existing labels.

**Reproduce.**
```
$PY kitchen_thresholds.py ../data
$PY -I kitchen_stop_at_credit.py <data>/downloads/gymrobotics-discover/minari ../data "slide cabinet" 25 episode_0
$PY -I kitchen_minari_credit.py <data>/downloads/gymrobotics-discover/minari ../data
```
The datasets are `D4RL/kitchen/{complete,partial,mixed}-v2` from `huggingface.co/datasets/farama-minari/D4RL`.

**Design intent.** The tolerance itself is intentional. The physical meaning on prismatic joints appears not to have been considered.
- Gupta et al. 2019 (Relay Policy Learning) §5: "A step is completed when the corresponding element in the scene is moved to within ϵ distance of its desired position". Appendix B: "ϵ set to 0.3".
- The paper describes the subtask as "slide open the cabinet" / "sliding the slider". A 7 cm gap in a 44 cm-travel door is not "slid open" in the sense the demos show (median 37 cm at the end of the replayed demos).
- The same ϵ in radians gives 60–80% of the motion for the hinged parts.
- Side note: the env docstring table lists the microwave goal as `0.37` (`kitchen_env.py:83`), but the code uses −0.75 (`kitchen_env.py:42`).

**Novelty.** Classification: **NEW**.
- **Closest prior work.**
  - This project's kettle finding: the same 0.3 norm applied to the 7-D kettle pose.
  - arXiv 2503.06814 (surfaced by web search; I did not read it in full) remarks that because kitchen rewards are "defined simply in terms of distance of object to goal, the agent does not have to execute interpretable behavior". This is a general caveat with no numbers.
- **Searches.** No issue, PR, paper or forum post quantifies per-subtask leniency or the slide-cabinet 7 cm credit. That covers Gymnasium-Robotics, D4RL, Minari and relay-policy-learning (log in §5).
- **Distinct from documented kitchen items.** It is not compute_reward on credited steps (#364), zero-action drift (#273), duplicated episodes (arXiv 2609.11014) or DataCollector references.

**Fix.** Use per-subtask tolerances in physical units, e.g. slide cabinet ≥ 0.30 m and microwave ≥ 0.6 rad without an upper cap. Alternatively, normalise each joint's error by its goal displacement. Either change needs new env and dataset versions.

---

## Finding 3: about half of FetchSlide's goals are inside the arm's reach

**Claim.** FetchSlide is specified as a task whose target "is outside of the robot's reach so that it has to hit the puck". In v4, the blocked-closed gripper can itself be driven to within 3 cm (horizontally) of the goal, at puck height, in **143 of 300 sampled goals (47.7%)**.

**Why it matters.**
- FetchSlide is one of the four standard Fetch/HER benchmarks: Plappert et al. 2018, Andrychowicz et al. 2017 and many HER follow-ups.
- The task is continuing and is scored at the final step. For about half of the goals the puck can therefore, in principle, be pushed onto the target and attended, rather than slid. Reported FetchSlide success rates then mix the advertised "hit and slide" skill with plain pushing.
- **This is a geometric, reproduced fact. I did not run a pushing policy myself.** The author of Gymnasium-Robotics PR #348 (docs only, Oct 2026) did, in passing: choosing a GIF episode from the RL Zoo TQC+HER FetchSlide policy (76/100 final-step success on v4), they found that "8 of the 14 successful candidates" were episodes "where the goal happens to be within reach and the arm just pushes the puck there". I have not re-run that policy.

**Evidence (1.4.2).**
- **Goal sampling.**
  - `envs/fetch/slide.py:173-189`: `target_offset=[0.4, 0, 0]`, `target_range=0.3`.
  - `envs/fetch/fetch_env.py:153-161`: goal = initial gripper + U(−0.3, 0.3) + offset, so goal x spans 1.09–1.69 m.
- **Reach test** (`repro/fetchslide_reach.py`, `data/fetchslide_reach.csv`).
  - A proportional controller drives the gripper to (goal_x, goal_y, puck height + 2 cm) within one episode's 50 steps, lifting over the puck on the way.
  - 143/300 goals are reached within 3 cm, and 161/300 within 5 cm.
  - Every goal with x < 1.370 m is reached. No goal with x > 1.387 m is reached.
- **Full-speed reach** (`repro/fetch_baselines.py`, `data/fetch_baselines_stdout.txt`). Driving straight ahead at full speed for 50 steps takes the grip site to x = 1.424 m.

**Reproduce.** `$PY fetchslide_reach.py 300 ../data/fetchslide_reach.csv`

**Design intent.**
- Plappert et al. 2018 §1.1: "the target position is outside of the robot's reach so that it has to hit the puck".
- The env docstring (`slide.py:45`): "reach the target position which is outside of the robot's workspace".

The goal distribution contradicts both statements for about half of the goals.

**Novelty.** Classification: **NEW-QUANTIFICATION**.
- PR #348 notes, in passing, that some goals are within reach and that a learned policy pushes the puck onto them.
- No issue, paper or doc quantifies the share of reachable goals (48%) or flags it as contradicting the task specification (log in §5).
- A related, older cheat was fixed in openai/gym #962 (2018): Fetch learned to move the table in FetchSlide.

---

## 3. Severity and confidence summary
- **Finding 1.** Confidence high: deterministic, reproduced three ways (sampling, nearby-pose search, MuJoCo integration through `env.step`). Severity high for Pen: a structural cap, plus a dense reward that is anti-shaped at 8% of goals. Severity medium for Block and Egg: success remains achievable but requires the longer rotation in 17–44% of episodes.
- **Finding 2.** Confidence high: threshold sweep through `env.step`, plus 43 replayed human demos. Severity medium: one of four scored subtasks in two widely used datasets can be earned by a 7 cm nudge. I have not shown that any published policy actually does this; it is a demonstrated opportunity, as with the kettle.
- **Finding 3.** Confidence high for the geometry (300 goals, scripted reach through `env.step`). Severity low–medium: about half of FetchSlide goals do not require the advertised skill. A third party has seen a published policy push the puck onto reachable goals (PR #348), but I did not re-verify that.

## 4. Checked, not reported as findings

**Adroit human demos mostly fail the env's own success test** (`repro/adroit_minari_success.py`, `repro/adroit_d4rl_vs_minari.py`, `data/adroit_*`). Classification: ALREADY-DOCUMENTED.
- Door: only 8/25 `door-human` demos ever reach the 1.35 rad success angle; the other 17 peak at 1.06–1.35 rad, i.e. 61–77°.
- Hammer: only 4/25 `hammer-human` demos drive the nail past the 1 cm success tolerance; the other 21 peak at 5–80 mm of the needed 81 mm.
- Pen: 17/25. Relocate: 25/25.
- The original D4RL `hand_dapg_v1` files and Minari `*-human-v2` are identical on this.
- MoDem (Hansen et al. 2022, arXiv 2212.05698) already states that "less than 5 of the human demonstrations achieve success" for Door and Hammer, and relaxes the criterion. These exact counts could be added as a quantification.

**Adroit dense reward signs in v1** (warning at import). ALREADY-DOCUMENTED: PR #220; fixed by the v2 envs in 1.4.3.

**Fetch trivial policies** (`repro/fetch_baselines.py`, `data/fetch_trivial_policies.csv`, 300 seeds, 50 steps).

| Env | Success at reset (object or gripper already within 5 cm) | Zero-action, final step | Random, any step |
|---|---|---|---|
| FetchReach | 1.7% | 2.3% | 20.3% |
| FetchPush | 7.0% | 7.0% | 7.7% |
| FetchSlide | 0.0% | 0.3% | 1.0% |
| FetchPickAndPlace | 3.7% | 3.7% | 3.7% |

These follow directly from the documented sampling ranges and show up at step 0 of every published learning curve, so they are not reported as new. Note that any-step scoring would give FetchReach a 20% random baseline; the standard final-step scoring gives about 1–2%.

**FetchPickAndPlace goals on the table** (50% by design, `target_in_the_air`). Not re-measured; it is documented in Plappert et al. 2018 §1.1 ("may be located on the table surface or in the air").

**Minari kitchen partial/mixed one-step episodes 311–328**, which start with the microwave (and in mixed, the bottom burner) already credited. Likely covered by the duplicated-episode analysis (arXiv 2609.11014). Not reported.

**Adroit Hammer palm-push and Pen transient success.** Not tested in the time box. The Hammer success tolerance in physical units: the nail is credited when its head is within 1 cm of the board site, i.e. 81 of 91 mm driven, against a docstring that says "entire length of the nail is inside the board". This is minor.

## 5. Novelty search log (18 Dec 2026)

**GitHub, via `gh search issues --include-prs`.**
- Farama-Foundation/Gymnasium-Robotics, queries: quaternion, arccos, angle_diff, pen, manipulate, rotation, ignore_z_target_rotation, goal_distance, "double cover", quat, "slide cabinet", BONUS_THRESH, "threshold kitchen", microwave, "kitchen task completion", "kitchen success".
  - Hits: #359/#360/#338/#349/#353/#369/#375 (rotation utils), #364/#336/#337/#341/#346/#356/#357/#383 (kitchen bookkeeping), #273, #166.
- I also listed all 388 issues and PRs (`gh issue list` / `gh pr list --state all`) and read #101, #111, #112, #220, #306, #343 and #352.
- Farama-Foundation/D4RL: "slide cabinet", BONUS_THRESH, "threshold kitchen", microwave, "kitchen task completion", "kitchen success". Only #99, about asset poses.
- Farama-Foundation/Minari: kitchen, adroit, success, pen, relocate, hammer, door. Nothing relevant beyond #106/#286/#303 (pen metadata).
- google-research/relay-policy-learning: same kitchen queries. Only #5 (duplicate demo files).
- openai/gym: "quaternion hand manipulate", "HandManipulate success", angle_diff, "manipulate.py rotation", HandManipulatePen. Nothing relevant.
- openai/robogym: quaternion, "rotation distance", pen. Nothing.
- "FetchSlide reach" and "FetchSlide" in Gymnasium-Robotics, openai/gym, openai/baselines and DLR-RM/rl-baselines3-zoo. Hits: GR PR #348 (the remark quoted in finding 3) and openai/gym #962 (table-sliding cheat).

**Web search.**
- "Franka Kitchen slide cabinet success threshold 0.3 partially open"
- "D4RL kitchen BONUS_THRESH 0.3 task completion criterion lenient …"
- "Franka kitchen evaluation threshold too lenient 0.3 joint distance subtask credited partially opened cabinet offline RL". Closest hit: the arXiv 2503.06814 remark above.
- "HandManipulatePen unreachable goals quaternion euler ignore_z_target_rotation bug success". Nothing.
- "FetchSlide goals within robot reach push puck instead of sliding …". Nothing.
- "D4RL door-human demonstrations not successful door angle 1.35 …" and "hammer-human/door-human success rate of the human demonstrations". Hit: MoDem.

**Papers read for design intent.**
- Plappert et al. 2018 (arXiv 1802.09464, §1.1–1.2).
- Gupta et al. 2019 (arXiv 1910.11956, §5 and App. B).

**Code history.**
- openai/gym `gym/envs/robotics/hand/manipulate.py` at tag 0.15.4, lines 107 and 112, has the identical code. It was introduced in commit 78c416e (#912, 2018-02-26).
- D4RL `kitchen_envs.py:22,27` has the identical slide-cabinet goal and threshold.

## 6. Files, camera notes, cleanup

**Repro scripts** (all in `repro/`):
- `hand_rotation_sign.py`, `pen_neighbourhood.py` (finding 1).
- `kitchen_thresholds.py`, `kitchen_stop_at_credit.py`, `kitchen_minari_credit.py` (finding 2).
- `fetchslide_reach.py` (finding 3).
- `fetch_baselines.py`, `adroit_minari_success.py`, `adroit_minari_progress.py`, `adroit_d4rl_vs_minari.py` (§4).
- `make_figures.py` (figure assembly).

**Figures.** These are raw MuJoCo frames pasted side by side unchanged, with a caption strip added above. Nothing is resampled or retouched, and nothing is AI-generated.
- Hand frames (fig1, fig2) use the env's own default camera (`hand_env.py:7-12`: distance 0.5, azimuth 55, elevation −25, lookat (1, 0.96, 0.14)) via `env.render()` at 1280×960.
  - In the Rotate variants the env itself draws the target ghost 0.15 m to the side (`manipulate.py:286-288`).
  - In fig2 the translucent target is hidden inside the pen because the pen is exactly on it.
- Kitchen frames (fig3) use a free camera that I added: lookat (0.05, 0.6, 2.45), distance 1.5, azimuth 90, elevation −8, rendered at 1600×1200 with `mujoco.Renderer`.
- The raw single frames are kept in `data/_frame_*.png` and `data/_kitchen_*.png`.
- The CSVs behind every number are in `data/`.

**Large files kept on D:** `<data>\downloads\gymrobotics-discover\`, about 340 MB.
- `minari\kitchen\{complete,partial,mixed}-v2`: 4 + 156 + 158 MB.
- Minari Adroit `*-human-v2`: 18 MB.
- `d4rl_orig\{door,hammer}-human-v1.hdf5`: 9 MB.

They are needed to rerun `kitchen_*` and `adroit_*`; delete the folder when no longer needed. No venv was created and no uv cache was used. All temporary files were in the session scratchpad and were removed.
