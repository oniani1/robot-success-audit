# VLA simulation benchmarks: LIBERO (primary) and SimplerEnv (secondary)

Bug hunt of 18 December 2026, about three hours. I modified no existing project file. Scripts are in `repro/`, raw outputs in `data/`, renders in `figures/`, and a machine-readable summary in `findings.json`.

## Setup

* **LIBERO:** `Lifelong-Robot-Learning/LIBERO` at `8f1084e3132a39270c3a13ebe37270a43ece2a01`, imported unmodified from `<data>\downloads\vla-sims\src\LIBERO`.
* **Toolchain:** robosuite 1.4.1, bddl 1.0.1, NumPy 1.26.4, Python 3.10. Two engines:
  * MuJoCo 2.3.7 in venv `<data>\envs\vla-sims`. This is the LIBERO-era 2.3.x line.
  * MuJoCo 3.2.7 in venv `<data>\envs\vla-sims-mj3`. This is 3.x before the 3.4 contact change of LeRobot #4390.
* **Shims (no LIBERO code changed):**
  * `repro/libero_shim.py` loads the `.pruned_init` files with a numpy-only unpickler instead of `torch.load`. They are plain numpy arrays in torch zip format.
  * It points `LIBERO_CONFIG_PATH` at a config on D:.
  * robosuite's Windows build needs `mujoco.dll` next to `binding_utils.py`, plus a private macro file with `MUJOCO_GPU_RENDERING=False`. Both live inside my venvs.
* **Evaluation moment:** every simulated check calls the env's own `_check_success()` after `env.step()`, exactly as LIBERO does. This is the pre-integration moment of `audit/other-sims` M1.
* **Restored-state checks:** these evaluate both the saved configuration and `q − dt·qvel`.
* **Hold-still protocol:** the OpenVLA/openpi loop (`reset()`, `set_init_state(init[i])`, then `[0,0,0,0,0,0,-1]`). Those loops ignore `done` for the first 10 steps and score from step 11.
* **Demonstrations:** HF `yifengzhu-hf/LIBERO-datasets` at `f13aa24`. I fetched only `states`, `actions` and the model XML by HTTP range reads (35 MB kept on D:), with no images.

## Ranked findings

| # | Finding | Status | Severity | Confidence |
|---|---|---|---|---|
| S1 | SimplerEnv Bridge put-on/put-in tasks credit an object still clamped in the gripper, hovering 1–4 cm above the target: **93/96** hold-without-release episodes. Scoring is last-step, and the contact filter ignores every robot link. | NEW-QUANTIFICATION (#113, #129) | High | High (physics); loop rule from source |
| S2–S4 | SimplerEnv credits a spoon lying on the table beside the towel (4/8) and a carrot held beside the plate rim (24/24). The xy test is a circle of the bbox half-diagonal. | NEW | Medium | High |
| F1 | Every stored init state of the LIVING_ROOM scenes 1–3 stores the ketchup 14.6 mm *inside* the table, and other objects up to 13.3 mm inside. This covers LIBERO-10 tasks 0 and 7 and LIBERO-90 tasks 46–59, all at 50/50 states. In the STUDY scenes under MuJoCo 2.3.7, the target book is thrown off the table while the robot holds still: in 4/50 states of LIBERO-10 task 5, and in 82/850 LIBERO-90 STUDY episodes. | NEW | Medium | High |
| F2 | LIBERO-Spatial tasks 0, 2 and 8 store the black bowl interpenetrating the plate in 17, 10 and 13 of 50 init states, by up to 7.5 mm. Before the policy acts, the bowl is shoved 20–60 mm. This gives a stored-state mechanism consistent with the symptom in LIBERO #131. | NEW-QUANTIFICATION | Low–medium | High |
| F3 | The "fixed" init states do not fix the scene. Fixture poses (cabinet, stove, rack, caddy, microwave) are re-drawn from the global NumPy RNG at every `reset()`: 20 mm span per axis, in 71 of 130 tasks. `set_init_state` restores only qpos/qvel, so the object–fixture layout of "init state i" changes with the seed (14–23 mm in the tested cases). | NEW-QUANTIFICATION | Low–medium | High |
| N1 | Initial-state success: **0** of 2,000 headline-suite episodes satisfy the goal at t=0, during a 15-step hold-still wait, or (for 80 of them) after 200 steps. In LIBERO-90, 0 of 4,500 do so at t=0 or during a 12-step wait. | Negative | — | High |
| N2 | LIBERO-Goal cross-task: **0** of 4,500 (demo of task A, goal of task B≠A) pairs satisfy B at any frame. The diagonal is 500/500. | Negative | — | High |
| N3 | Predicate thresholds are strict, not lenient. The `under()` transform bug (PR #153) is dormant in the stock wine-rack task. | Negative | — | High |

The only findings where a checker certifies the wrong behaviour are SimplerEnv's (S1–S4). On LIBERO, every checker-side experiment the brief asked for came back clean (N1–N3), beyond what #145, #149, #153, #156 and #157 already document. The LIBERO positives (F1–F3) concern what the "fixed initial states" actually contain. Each changes the scene a policy is scored on, either silently or across engine versions.

---

### F1. LIBERO initial states that start inside the table, and target books that leave it (NEW)

**Claim.**

1. **Objects stored inside the table.** In every one of the 50 stored init states of two LIBERO-10 tasks, several objects are stored with their collision geometry inside the living-room table. The amounts are identical in every state:
   * **Task 0** (`LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket`): ketchup 14.59 mm, milk 13.26 mm, orange juice 13.26 mm, alphabet soup 7.68 mm (a goal object), butter 2.74 mm.
   * **Task 7** (`LIVING_ROOM_SCENE1_…alphabet_soup_and_the_cream_cheese_box…`): ketchup 14.59 mm, alphabet soup 7.68 mm (a goal object).
   * **What this does.** The first physics steps eject these objects. In 3/50 (task 0) and 1/50 (task 7) episodes they knock neighbours 55–242 mm across the table before the policy's first action.
2. **Target book thrown off the table (task 5).** In LIBERO-10 task 5 (`STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy`) under MuJoCo 2.3.7, the robot holds still and the **target book** is thrown off the table in init states 18, 28, 40 and 43.
   * Horizontal displacements are 243, 4,121, 609 and 1,058 mm.
   * Final heights are 0.004 m (on the floor), 2.73 m, 0.91 m and 2.37 m.
   * MuJoCo prints `Nan, Inf or huge value in QACC at DOF 9` at t = 0.548 s, that is step 11. DOF 9 is the first DOF after the robot's nine, which by the object order is the book's free joint.
   * Under MuJoCo 3.2.7 the same four states keep the book standing on the table (`figures/fig2_*`).
3. **LIBERO-90 (2.3.7 scan).** I scanned all 4,500 episodes with 12 hold-still steps.
   * **Ketchup inside the table everywhere.** The 14.59 mm ketchup-in-table penetration is present in 50/50 states of all 14 LIVING_ROOM_SCENE1–3 tasks (46–59), 700 episodes.
   * **Objects thrown in the STUDY scenes.** In the 17 STUDY-scene tasks (73–89), an object moved more than 200 mm in 82/850 episodes: the black book 67 times, a yellow book 13 times, the red mug twice. The maximum was 10.1 m (task 87).
   * **Solver warnings.** 34 STUDY episodes logged MuJoCo's `mjWARN_BADQACC` instability warning.
   * **KITCHEN_SCENE10.** Bowl/pudding and butter/butter pairs overlap by 6–11 mm in 1–6 states per task. The bowl moved more than 200 mm in 6 episodes.
   * **Re-run under MuJoCo 3.2.7.** I re-ran all 118 LIBERO-90 episodes flagged under 2.3.7 (`data/flagged90_mj327.csv`).
     * The **STUDY ejections vanish.** Only 1 episode still moves an object more than 20 mm (31.5 mm), none moves one more than 200 mm, and there is no instability warning.
     * The **KITCHEN_SCENE10 ejections persist.** 5 episodes still move the bowl more than 200 mm, up to 1.01 m. They are driven by stored overlaps, not by the engine.
     * The **LIVING_ROOM knock-ons persist**, up to 106 mm.
   * **The two mechanisms.** One is geometry stored in the init files: objects inside the table or inside each other. It holds under both engines. The other is a MuJoCo-2.3.7-only instability in the STUDY scenes, where the books stand on edge.

**Why it matters.**

* **The stored state is not the start state.** The benchmark's promise is that "init state i" is a fixed, reproducible start. In these tasks the stored state is physically impossible, so the scene a policy sees is whatever the contact solver makes of it.
* **The physics engine version changes the task.**
  * Under 2.3.7, 4 of the 50 episodes of LIBERO-10 task 5 are unwinnable: the book is gone before step 11. That caps the task at 92%, or 0.8 points of the LIBERO-10 average. MuJoCo 3.2.7 has no such cap.
  * In LIBERO-90's STUDY scenes the 2.3.7 loss is about 10% of episodes.
  * The LIVING_ROOM and KITCHEN_SCENE10 artifacts occur under either engine.
* **For VLA numbers.** LIBERO-10 ("LIBERO-Long") is one of the four headline suites (OpenVLA, π0, OpenVLA-OFT, SmolVLA). Few papers report their MuJoCo version, so LIBERO-10 numbers from different toolchains are not strictly on the same episodes. The effect is small, under 1 point, but it is systematic.

**Evidence.**

* **Penetration depths.** `data/pen_t0_headline.csv` (`repro/pen_t0.py`): penetration after `set_init_state` with no step, as the deepest contact per body pair, excluding the robot.
* **Displacements.**
  * `data/initscan_B.csv`, columns `max_xy_disp_mm` and `max_disp_obj`.
  * `data/flagged_mj237.csv` and `data/flagged_mj327.csv` (`repro/rerun_flagged.py`): the same episodes under each engine.
  * Task 0: cream cheese moves 242 mm (2.3.7) or 152 mm (3.2.7) in init 45, with orange juice 100/85 mm and milk 114/97 mm.
  * Task 5: no task-5 episode is flagged under 3.2.7.
* **Book trajectory.**
  * `repro/explode_probe.py libero_10 5 black_book_1 28 0 1 2 3` shows identical book trajectories for four reset seeds, so fixture placement is not the cause.
  * The book drops 54 mm, rests from step 3 to step 10, then jumps 1.77 m at step 11.
* **Code paths.**
  * Init states are loaded verbatim: `env_wrapper.py:136-145`, `set_init_state` → `set_state_from_flattened` + `forward`.
  * The stored states were produced by the region samplers in `bddl_base_domain.py:757-777`.

**Reproduce.**

```
<data>\envs\vla-sims\Scripts\python.exe -I repro\pen_t0.py data\pen_t0.csv libero_10:0 libero_10:7 libero_10:5
<data>\envs\vla-sims\Scripts\python.exe -I repro\explode_probe.py libero_10 5 black_book_1 28 0
<data>\envs\vla-sims-mj3\Scripts\python.exe -I repro\explode_probe.py libero_10 5 black_book_1 28 0
<data>\envs\vla-sims\Scripts\python.exe -I repro\figures.py figures book
```

**Design intent.**

* LIBERO's maintainers describe the null-action warm-up as "just for stabilizing the physics (e.g., sometimes the objects are not perfectly aligned…)" (issue #16). Settling is therefore intended.
* Init states that put a goal object 7.7 mm into the table in 100% of states, and a book that leaves the table, are not "not perfectly aligned".
* The penetration depths are constant across all 50 states. That points to a fixed vertical-offset error for these HOPE objects on the living-room table, not to random placement.
* I did not find the cause in the asset files within the time box.

**Novelty search.** No matching report was found.

* GitHub searches: "penetration", "fly", "unstable", "explode", "QACC", "overlap" in the LIBERO repo; global issue searches for "LIBERO penetration table", "LIBERO object flies away", "LIBERO book falls", "LIBERO explode initial state" and "LIBERO unstable simulation QACC".
* I also read #141 and LeRobot #4390. Those cover a *different* task (Spatial 5, bowl on ramekin, MuJoCo ≥3.4). This finding is a new instance of the same class, init-state validity depending on engine version, in LIBERO-10.

**Severity: medium. Confidence: high** for the penetrations and the 2.3.7 ejection. I have not established the cause of the 2.3.7 instability.

---

### F2. LIBERO-Spatial: the target bowl is stored inside the plate and shoved 2–6 cm before the policy acts (NEW-QUANTIFICATION of #131)

**Claim.** The stored init states put a black bowl interpenetrating the plate in three Spatial tasks:

| Spatial task | Bowl | Init states with bowl–plate penetration | Max penetration | Init states where the bowl is shoved >20 mm in 15 hold-still steps | Max shove |
|---|---|---|---|---|---|
| 0, "…between the plate and the ramekin…" | target bowl | 17/50 | 7.47 mm (median 2.84) | 9/50 | 56 mm |
| 2, "…from table center…" | the *other* bowl | 10/50 | 6.53 mm | 5/50 | 54 mm |
| 8, "…next to the plate…" | target bowl | 13/50 | 4.89 mm | 9/50 | 60 mm |

In the worst cases the plate itself also slides about 21 mm. The numbers are identical under MuJoCo 2.3.7 and 3.2.7 (`data/flagged_mj237.csv` vs `data/flagged_mj327.csv`), so this is geometry stored in the init files, not solver behaviour.

**Why it matters.**

* **The scene the policy sees is not the stored one.** In 18/100 episodes of Spatial tasks 0 and 8, the target bowl is shoved 2–6 cm by the contact solver before the policy's first action.
* **Hidden from evaluators.** The shove happens during the warm-up, before most eval scripts record a frame, so it is invisible in rollout videos.
* **Bears on #131.** It is a plausible mechanism for the report there that in some Spatial task-0 test episodes "the black bowl is not actually located between the plate and the ramekin". That issue attributed the symptom to gravity in a fork. The overlap is in the stored states themselves and occurs identically under both engines. I did not reproduce #131's exact images.
* **For headline numbers.** The size of the effect on headline numbers is unknown but bounded: it touches ≤ 23 of the 500 Spatial episodes.

**Evidence.**

* `data/pen_t0_headline.csv`, `data/initscan_A.csv`, and `data/flagged_*.csv`.
* `figures/fig1_spatial8_init33_bowl_plate_overlap.png` shows Spatial task 8, init 33: the stored state with the bowl overlapping the plate rim, and the same scene after 10 hold-still steps, with the target bowl moved 60 mm.

**Reproduce.** Run `repro/pen_t0.py data\x.csv libero_spatial:0 libero_spatial:2 libero_spatial:8` and `repro/figures.py figures spatial_overlap`.

**Design intent.**

* The BDDL regions place the bowl "between" and "next to" the plate. Each region is a 2 cm box (e.g. `between_plate_ramekin_region (-0.06 0.19 -0.04 0.21)`).
* The samplers are meant to reject overlapping placements (`ensure_valid_placement`), but the plate and bowl radii overlap at these distances.
* The instruction still roughly holds after the shove: the bowl is still between the plate and the ramekin.

**Novelty.**

* LIBERO #131 reports the symptom only, with an incorrect cause.
* #141 and LeRobot #4390 cover Spatial *task 5* under MuJoCo ≥ 3.4.
* Searches: "overlap", "penetrat", "LIBERO bowl overlaps plate" returned nothing.

**Severity: low–medium. Confidence: high.**

---

### F3. "Fixed initial states" do not fix fixtures: the seed changes the scene (NEW-QUANTIFICATION)

**Claim.**

* **How fixtures are placed.** LIBERO creates fixtures without a free joint:
  * `problems/libero_*_manipulation.py:48-52` passes `joints=None`;
  * so their pose is model data (`body_pos` and `body_quat`), not simulation state.
* **Placement is redrawn at every reset.**
  * Every `reset()` redraws fixture placement from the global NumPy RNG: `bddl_base_domain.py:604-616` (`MultiRegionRandomSampler`), written at `bddl_base_domain.py:773-777`.
  * The sampler draws with `np.random.uniform`: `regions/base_region_sampler.py:80`, `:94`.
  * robosuite skips this only for `reset_from_xml_string` (`deterministic_reset`, `robosuite/environments/base.py:554-563`).
* **The init state restores only the rest.** `set_init_state` then restores only time, qpos and qvel (`env_wrapper.py:136-145`).

**Measurements.**

* **Fixtures move, objects do not.** Across the 50 episodes of each task, fixture positions span 20.0 mm per axis in 10/10 Spatial, 10/10 Goal and 5/10 LIBERO-10 tasks, and 46/90 LIBERO-90 tasks (`repro/fixture_span.py`). LIBERO-Object has no fixtures.
* **Seed test.** For one init state and 10 reset seeds:
  * the restored objects are identical to 0.0 mm;
  * fixtures move 16–19 mm;
  * the target bowl's position *relative to the cabinet/stove it rests on* changes by up to 22.6 × 15.6 mm.

  The tested tasks are Spatial 4 (bowl in drawer), 7 (bowl on stove) and 9 (bowl on cabinet) (`data/fixture_seed.csv`, `figures/fig3_*`).
* **Same result under the evaluation default.** With `hard_reset=True` (`repro/hardreset_check.py`), Spatial task 9 at init 0 gives:
  * seed 0: cabinet x = 0.0367 m, stove x = −0.4004 m;
  * seed 7: cabinet x = 0.0205 m, stove x = −0.4154 m;
  * the bowl is identical (0.0389, −0.2651) in both;
  * seed 7 run twice gives identical poses, so placement is deterministic per RNG stream.

**Why it matters.**

* **Seed-dependent scenes.** Papers report LIBERO on "the 50 fixed initial states", and they are not fixed. The cabinet, stove, wine rack, desk caddy and microwave layout depends on how much of the global RNG was consumed before each `reset()`. That depends on the seed, the task order, the vectorisation and the eval script.
* **The copied comment.** The comment `env.seed(0)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state` appears in:
  * OpenVLA's `experiments/robot/libero/libero_utils.py:24`;
  * openpi's `examples/libero/main.py:195`, with `seed=7`. Both are current default branches, checked with `gh api`;
  * at least 20 further public VLA repositories (Magma, SimpleVLA-RL, MolmoAct, AgiBot-World, DeepThinkVLA and others; `gh search code`).
  * The comment misattributes the effect. Objects are restored exactly; *fixtures* move.
* **Unequal impact on goals.**
  * Goals attached to fixtures (stove cook region, cabinet top, drawers, rack, caddy compartments) shift by up to 2 cm between codebases.
  * Goals between movable objects do not.
* **Unknown size.** I did not measure the effect on policy scores; that needs rollouts of a VLA checkpoint. The finding is a comparability caveat, not a known score shift.

**Reproduce.**

```
python -I repro\fixture_seed.py data\fixture_seed.csv 10 10 3 libero_spatial:4:akita_black_bowl_1:wooden_cabinet_1 libero_spatial:7:akita_black_bowl_1:flat_stove_1 libero_spatial:9:akita_black_bowl_1:wooden_cabinet_1
python -I repro\summarize_fixture.py data\fixture_seed.csv
```

**Design intent.**

* The maintainers say fixed init states were made by "initializing the customized environments multiple times and taking the initial state from different random seeds… You can record a set of those initial states to reproduce your experiment results" (LIBERO #34). The stated intent is reproducibility, which the fixture redraw defeats.
* The released demos store fixture poses in their per-demo `model_file` XML, but the `.pruned_init` files do not.

**Novelty.** I found no issue or paper that diagnoses this.

* Repo searches: "fixture", "seed", "deterministic", "init state", "placement", "cabinet position".
* Global searches: "LIBERO fixture position reset", "LIBERO set_init_state fixture".
* The copied comment shows the community noticed the symptom. LeRobot's docs tell users to keep `--seed` fixed. Jiang et al. (2606.04233, App. B) study bitwise non-determinism across hardware, not this mechanism.

**Severity: low–medium. Confidence: high** for the mechanism; the score impact is unmeasured.

---

### N1. No initial-state or settle success (negative, all five suites)

**Protocol.**

* Run 50 episodes per task, each through `reset()` then `set_init_state`.
* Check `_check_success()` at t=0, after each of the first 15 (LIBERO-90: 12) OpenVLA dummy steps, and, for init states 0–1 of the headline suites, through step 200.
* Seeds are deterministic per episode.

**Result.** `data/initscan_*.csv`, `repro/summarize.py`, all under MuJoCo 2.3.7:

* **Headline suites:** 0/2,000 at t=0, 0/2,000 during the 15-step wait, and 0/80 after 200 steps.
* **LIBERO-90:** 0/4,500 at t=0 and 0/4,500 during the 12-step wait. There was no long settle for LIBERO-90, because of the time box.

The only goal predicate already true at the start is `Turnon flat_stove_1` in LIBERO-10 task 8 and LIBERO-90 KITCHEN_SCENE8. That is by design: the stove starts on, and the goal is that it stays on. This matches the init files' origin: the samplers place objects in disjoint init regions.

### N2. LIBERO-Goal: no instruction's goal is satisfied by another instruction's demonstration (negative)

**Scene check.** All 10 LIBERO-Goal BDDLs share objects, fixtures, regions and the 79-d state layout (`repro/goal_scene_check.py`).

**Protocol.**

* For each of the 500 demos, restore every saved state with the demo's own fixture poses, parsed from its `model_file`.
* Evaluate all 10 goals at the saved and the pre-integration configuration (`repro/crosstask.py`, `data/crosstask_goal.csv`).

**Result.**

* **Diagonal:** 500/500, at any frame and at the final frame.
* **Off-diagonal:** 0/4,500 pairs at any frame, at either moment.

Within the released demonstrations, no LIBERO-Goal instruction is satisfiable by behaviour that executes a different instruction. Probe-style shortcut solvability (Jiang et al.) is a separate question.

### N3. Predicate audit: thresholds are strict, and the rotation bugs are known

**Thresholds.**

* **Strict (no "1 cm open"):**
  * Drawers: `Open` needs qpos < −0.14 m of a −0.16 m range (`articulated_objects.py:181-194`).
  * Microwave: `Open` < −1.3 rad of −2.094 (`:62-75`).
  * Stove: `TurnOn` ≥ 0.5 rad (`:238-254`).
* **`Close` and `TurnOff` need slightly more than "back at zero":**
  * Drawers need qpos > 0.0, into the +0.01 m over-travel (`:190-194`). An untouched drawer at its XML default of exactly 0 is *neither* Open nor Close.
  * The stove knob needs qpos < 0.0 within a −0.005 rad lower limit (`:256-268`). Yet the burner glow switches off below 0.5 rad, so for knob angles in [0, 0.5) rad the scene *shows* "off" while `TurnOff` is false.
  * Hypothesis, not verified: this can deny a visually correct "turn off the stove" (LIBERO-90 KITCHEN_SCENE8 only) or "…and close it" ending. I had no time to measure released demos' final knob and drawer values.

**Rotation bugs.**

* `SiteObject.in_box` and `under` are not rotation-correct. This is already documented in #145, PR #153 and PR #156.
* I checked the one stock headline goal where `under()`'s R-vs-Rᵀ error could matter: the wine-rack slot, a site tilted 62.5° about x, LIBERO-Goal task 9.
  * With the rack at yaw π, the site's world rotation is symmetric (R = Rᵀ to 2e-6°), so the bug is dormant.
  * All 50 demos give identical verdicts with either transform (`repro/winerack_geom.py`, `data/winerack_demos.csv`).
* **Lead, not checked.** The top-down render in fig. 3 shows the wooden cabinet in LIBERO-Spatial at a yaw that is not a multiple of 90°. Goals on cabinet sites in scenes with such yaws, if any exist outside Spatial, are where #145 and #153 would change stock verdicts.

---

## SimplerEnv

A sub-investigator did this part. Its notes, scripts and CSVs are in `simplerenv/` (`simplerenv/NOTES.md`). I spot-checked:

* the code lines below at the pinned commits;
* the hover CSV, recounted: 93/96 episodes are successful while the object is still grasped.

**Setup.**

* **Pins:** SimplerEnv `eddb5690749a1e34267807c0f7b5eede323918d7` and ManiSkill2_real2sim `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682` (the submodule pin).
* **No native Windows build.** sapien 2.2.2 ships only manylinux wheels, so it ran under WSL2 (Python 3.10, sapien 2.2.2).
* **Renderer stubbed.** SAPIEN's Vulkan renderer cannot start in WSL2, so the renderer was stubbed at runtime. PhysX, `evaluate()`, the controllers and the reset/settle code ran unmodified. There are no SimplerEnv figures.
* **Evidence level.**
  * Physics results are VERIFIED. They come from scripted grasp/carry/hold through `env.step`, on all 24 official episode ids per task.
  * The scoring rule of the official loop is from source, since `run_maniskill2_eval_single_episode` itself was not executed.

**Official scoring (from source).**

* **Episodes run to the end.** `simpler_env/evaluation/maniskill2_evaluator.py:110` loops `while not (predicted_terminated or truncated)`, so success does not end the episode.
* **Only the last step counts.** `:126` overwrites `success` every step, so the verdict is the success flag at the last executed step. That is step 60, or 120 for the eggplant, for Octo, which never terminates; for RT-1-style models it is whatever step they terminate at.
* **No latch.** Success is recomputed every step and not latched (`sapien_env.py:552-580`).
* **Transient success.** It cannot count for a policy that runs to the time limit. It can for one that emits terminate at that moment.

**Findings** (ManiSkill2_real2sim `mani_skill2_real2sim/envs/custom_scenes/put_on_in_scene.py`):

| # | Claim | Evidence | Status |
|---|---|---|---|
| S1 | Success is credited while the object is still clamped in the gripper, even hovering in the air above the target. | `success = src_on_target` (:121) has no release term. The contact filter ignores **all robot links** (:98-100) and is switched off for spoon (:276-278) and eggplant (:452-455). A never-release hover scores **93/96** (carrot 24/24, spoon 21/24, eggplant 24/24, stack 24/24), with median air gaps of 1.0, 1.7, 4.3 and 1.4 cm. Pressing onto the target while still clamped scores 95/96. Counting robot links in the filter rejects 16/16 of the hover end states. | NEW-QUANTIFICATION. The behaviour is reported in SimplerEnv #113 and #129; the rates and the robot-link mechanism are new. |
| S2 | A spoon lying on the table *beside* the towel, touching only the table, counts as "on the towel". | 4/8 settled placements 2 mm outside the towel edge are credited. The COM sits 6.7 cm from the towel COM against a 7.37 cm circle (xy test :84-87). | NEW. Design intent at :277 allows spoons "partially on the table cloth"; this case is *not* on the cloth. |
| S3 | A carrot held beside the plate, never over it, counts as "on the plate". | Carrot held 2.8 mm above the table, nearest point 0.41 cm outside the rim: 24/24 credited. | NEW |
| S4 | The acceptance region is a circle of the target-bbox half-diagonal + 3 mm, with z only "above". The source COM can lie 0.9–3.7 cm outside the target footprint and hover 1.6–4.8 cm above it. | Geometry probe on the four tasks (`simplerenv/audit_geometry.py`). | NEW |
| S5 | There is no consecutive-success requirement. The 5-step `consecutive_grasp` counter (:67-73) only feeds stats, and the shipped metric script uses the single-step grasp flag. | `tools/calc_metrics_evaluation_videos.py:930-931` | NEW (minor) |

**Relevance.**

* **What Bridge numbers certify.** SimplerEnv's WidowX "visual matching" numbers appear in Octo, OpenVLA, π0 and many later VLA papers. Under this checker, a Bridge "success" means only that at the last step the object's centre was near and above the target. It does not mean the object was released or even resting.
* **How large the effect is.** How often published policies end in the held or beside-target states was not measured; that needs policy rollouts. The ManiSkill3 port's force-based clause (source–target contact > 0.05 N) rejects hovering, but it still accepts press-while-grasped (`simplerenv/NOTES.md`).

**Novelty search.**

* GitHub: full issue and PR dumps (SimplerEnv: 118 issues, 18 PRs; ManiSkill2_real2sim: 3 issues, 1 PR), scanned with 31 patterns, plus 54 logged `gh` queries (`simplerenv/novelty/`).
* Web: 4 searches.
* Papers: Jiang et al. (2606.04233) runs no predicate audit on SimplerEnv. SimAudit (2611.25179) and Chen et al. (2609.37771) do not cover SimplerEnv.

---

## Novelty search log (all run 18 Dec 2026)

* **LIBERO repo:**
  * `gh issue list --state all` (118 issues) and `gh pr list --state all` (45 PRs) are saved in `data/libero_issues.txt` and `data/libero_prs.txt`.
  * Read in full: #157, #149 (with the demo comment), #145, #141, #131, #106, #34, #23, #16, #12, #71, PR #153 and PR #156.
* **Repo searches** (`gh search issues --repo Lifelong-Robot-Learning/LIBERO …`): fixture, seed, deterministic, init state, placement, cabinet position, stove position, penetrat, fly, unstable, explod, QACC, overlap.
* **Global GitHub searches:**
  * Issues: "LIBERO fixture position reset", "LIBERO set_init_state fixture", "LIBERO seed affects object positions", "LIBERO penetration table", "LIBERO object flies away", "LIBERO book falls", "LIBERO explode initial state", "LIBERO unstable simulation QACC", "LIBERO bowl overlaps plate".
  * Code: "seed seems to affect object positions" returned ≥20 repositories.
* **LeRobot:** #4390 (read) and #4152 (title only: a LeRobot autoreset init-state ordering issue). Search: "libero init state", "libero seed fixture".
* **Papers:**
  * Jiang et al., arXiv 2606.04233. I read the abstract and the full HTML: §3, §5, App. A and the B.2 excerpt. It does not cover init-state physics, fixtures, predicates or cross-task satisfaction.
  * SimAudit (2611.25179) and Q. Chen et al. (2609.37771) are listed as already covering general checker auditing; I did not re-read them.
* **Web:**
  * "LIBERO set_init_state fixture positions randomized reset seed fixed initial states not deterministic": LeRobot docs advise a fixed `--seed` and warn that soft and hard resets differ; TorchRL wrapper docs.
  * "seed seems to affect object positions even when using fixed initial state": no relevant hit.

## Housekeeping

| Kept on D: | Size (approx.) | Why |
|---|---|---|
| `<data>\envs\vla-sims` | ~1 GB | MuJoCo 2.3.7 LIBERO env for re-runs |
| `<data>\envs\vla-sims-mj3` | ~1 GB | MuJoCo 3.2.7 comparison env |
| `<data>\downloads\vla-sims\src\LIBERO` | ~0.6 GB | pinned LIBERO checkout (assets needed by both envs) |
| `<data>\downloads\vla-sims\demos` | 35 MB | LIBERO-Goal states/actions/XML as npz, no images. I deleted the 223 MB range-read block cache. |
| `<data>\downloads\vla-sims\libero-config` | <1 KB | LIBERO config, so nothing is written to `~/.libero` |

| `<data>\envs\vla-sims-simpler` | 0.95 GB | WSL2 Linux venv for SimplerEnv (sapien 2.2.2) |
| `<data>\downloads\vla-sims\simpler` | 0.5 GB | pinned SimplerEnv + ManiSkill2_real2sim checkouts (with assets) |

* I deleted the uv cache (`<data>\downloads\vla-sims\uv-cache`, 1.9 GB), the LIBERO range-read block cache (223 MB), the empty `datasets` folder, all `__pycache__` folders, and my dev scripts.
* All of the above can be deleted once the findings are published. The two LIBERO venvs need the `src\LIBERO` checkout.

## Reproduce everything

Run from this folder with `$py = <data>\envs\vla-sims\Scripts\python.exe`, which is MuJoCo 2.3.7. Use `vla-sims-mj3` for 3.2.7. Set `OPENBLAS_NUM_THREADS=1`. Every script runs with `-I` and inserts its own folder on `sys.path`.

```
# N1: initial-state scan (args: out, wait steps, long horizon, #long states, suite:index ...)
$py -I repro\initscan.py data\initscan_A.csv 15 200 2 libero_spatial:0 ... libero_object:9
$py -I repro\initscan.py data\initscan_B.csv 15 200 2 libero_goal:0 ... libero_10:9
$py -I repro\initscan.py data\initscan_90A.csv 12 12 0 libero_90:0 libero_90:2 ...   # and odd indices to _90B
$py -I repro\summarize.py data
# N2: LIBERO-Goal cross-task (demos fetched by byte ranges first)
$py -I repro\fetch_demos.py <data>\downloads\vla-sims\demos libero_goal/<task> ...
$py -I repro\crosstask.py <data>\downloads\vla-sims\demos data\crosstask_goal.csv
# N3: wine-rack under() check
$py -I repro\winerack_geom.py <data>\downloads\vla-sims\demos data\winerack_demos.csv
# F1/F2: penetrations, flagged re-runs under both engines, figures
$py -I repro\pen_t0.py data\pen_t0_headline.csv libero_spatial:0 libero_spatial:2 libero_spatial:8 libero_10:0 libero_10:7 libero_10:5
$py -I repro\rerun_flagged.py data\initscan_A.csv,data\initscan_B.csv data\flagged_mj237.csv 20 15
<data>\envs\vla-sims-mj3\Scripts\python.exe -I repro\rerun_flagged.py data\initscan_A.csv,data\initscan_B.csv data\flagged_mj327.csv 20 15
<data>\envs\vla-sims-mj3\Scripts\python.exe -I repro\rerun_flagged.py data\initscan_90A.csv,data\initscan_90B.csv data\flagged90_mj327.csv 20 12
$py -I repro\figures.py figures spatial_overlap ; $py -I repro\figures.py figures book ; $py -I repro\figures.py figures fixture
# F3: fixture re-draw
$py -I repro\fixture_seed.py data\fixture_seed.csv 10 10 3 libero_spatial:4:akita_black_bowl_1:wooden_cabinet_1 libero_spatial:7:akita_black_bowl_1:flat_stove_1 libero_spatial:9:akita_black_bowl_1:wooden_cabinet_1 libero_spatial:2:akita_black_bowl_1:wooden_cabinet_1
$py -I repro\fixture_span.py data
```

* `repro/goal_scene_check.py` and `repro/dump_goals.py` list goals and show that the LIBERO-Goal scenes are identical.
* `data/goals.json` holds every task's goal, init predicates and regions.
* **Limits.**
  * No VLA checkpoint was rolled out, so no score impact is measured.
  * All scans hold the robot still.
  * The 2.3.7-only instability was not traced to a cause.


