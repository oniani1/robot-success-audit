# robomimic / robosuite success checks: what the scores certify

18 December 2026 · robosuite 1.4.1 (dataset `env_version`), MuJoCo 2.3.7, robomimic 0.3.0 · all 1,000 proficient-human (PH) low_dim demos of Lift, Can, Square, Transport and ToolHang · 251,741 stored reward labels · 130 released-policy episodes

**Bottom line.** Three new, verified checker problems, ranked below.

1. **ToolHang credits a moment, not a hang.** Credit starts when the wrench is 5–10 % of the way onto the hook (threshold 5 %) and still falling. Both robomimic and Diffusion Policy score any single credited step. With the robot removed, 15 of 200 first-credit states lose credit within 2 s; in 14 of them the wrench slides back to the hook tip. The released BC-RNN checkpoint scores 9/50 by the any-step rule and 7/50 at the last step.
2. **Square's "released" test cannot see a handle grasp.** The handle sits 5.4 cm from the nut centre, beyond the 4.24 cm distance that `NutAssembly` treats as "let go". Lowering a held nut onto the peg is credited while both fingerpads grip it in 44 of 50 constructed continuations. Humans and the released policy drop the nut, so this is latent.
3. **ToolHang's "robot is not touching the tool" test only looks at the two fingerpads.** At first credit, the palm or finger bodies touch the wrench in 52 of 200 PH demos, pushing it down with a median 12 N. Removing the robot changes little, so this is a mismatch between stated intent and code, with small measured effect.

Honest nulls are in "Context". Early credit in Can and Square is harmless in the data and for BC-RNN, the stored labels reproduce exactly, and Transport flickers but always recovers.

---

## Setup and version pinning

| Item | Pinned version | Note |
|---|---|---|
| Datasets | `{task}/ph/low_dim_v141.hdf5` from the robomimic v0.3 registry (`robomimic/__init__.py`@v0.3.0 L58–71) | `env_args.env_version = "1.4.1"`, `reward_shaping: false`, OSC_POSE, 20 Hz |
| robosuite | PyPI 1.4.1 = branch `v1.4.1` @ `c848ca8` | Checker files are identical to the branch except for line endings. `pick_place.py` has two extra keyword arguments whose defaults reproduce the branch. Line numbers below are for the branch. |
| MuJoCo | 2.3.7 | |
| robomimic | 0.3.0 (`40e427a`) | |
| Diffusion Policy | `5ba07ac` | |
| Policies | robomimic model-zoo BC-RNN low_dim (v0.1) for Square, Transport, ToolHang | They were trained on the mujoco-py `offline_study` branch. In 1.4.1 they score 35/50 (zoo: ~84 %), 9/50 (~14 %) and 15/30 (~78 %). |

Windows workarounds are in [`repro/setup_env.ps1`](repro/setup_env.ps1). None of them touch physics or checker code:
- copy `mujoco.dll` into `robosuite/utils`;
- add a `macros_private.py` with GPU (EGL) rendering off;
- add a 4-line `mujoco_py` stub, because robomimic 0.3.0 imports it only to name an exception;
- install robomimic with `--no-deps`, because `egl_probe` does not build.

**State reconstruction.** Saved state *t* precedes action *t*, so the credit the live env reports after action *t* is the checker evaluated on saved state *t+1*.
- All 251,741 stored `rewards` before each demo's last transition equal `_check_success()` on the next saved state. robomimic computes them the same way (`dataset_states_to_obs.py`@v0.3.0 L97–119).
- Contact-based sub-checks see contacts computed before the last 2 ms substep. A live `env.step` from saved state *k−1* therefore reproduces the first credit in 182/200 ToolHang and 194/200 Square demos. Object error is a median 0.5 mm (ToolHang) and 1.9 mm (Square).
- For continuations, the Panda gripper's internal command ramp (`current_action`, 0.01 per 2 ms substep, `panda_gripper.py` L43–58) is rebuilt from the recorded actions, because saved states do not contain it.

---

## F1. ToolHang credits the instant the wrench crosses 5 % of the hook (NEW)

**Claim.** ToolHang's checker passes the first instant the wrench's hole reaches 5 % of the way along the hook, while the wrench is still dropping. robomimic and Diffusion Policy score that instant as a success. The wrench is no longer credited at the end in 7.5 % of human first-credit states (2 s later, robot removed) and in 2 of 9 credited episodes of the released BC-RNN policy (at step 700).

**Why it matters.** ToolHang is robomimic's hardest task and the one that separates methods:
- robomimic (Mandlekar et al. 2021) reports it for BC, BC-RNN, HBC, IRIS, BCQ and CQL (main results table, p. 3; image results, p. 6);
- Diffusion Policy (Chi et al. 2023), Tables 1–2, for DP-C/T, LSTM-GMM, IBC and BET;
- follow-ups that copy DP's runner.

Both protocols score any step:
- robomimic: `terminate_on_success = True` (`config/base_config.py`@v0.3.0 L123), with success OR-ed over steps and the rollout ended at the first credit (`utils/train_utils.py` L236–252). The paper's wording is "success rate over a maximum horizon" (p. 5).
- Diffusion Policy: `max_reward = np.max(all_rewards[i])` over a 700-step episode (`env_runner/robomimic_lowdim_runner.py` L331, `robomimic_image_runner.py` L338, `config/task/tool_hang_lowdim.yaml` L23). The env reward is the sparse success flag (`reward_shaping: false`).

**Reading of published numbers.** A ToolHang score is the fraction of episodes in which the wrench passed 5 % insertion for one 50 ms step. That is an upper bound on "hangs the wrench". The gap is 2 of 9 credited episodes (22 %) for the one released policy we could run. For DP's near-ceiling ToolHang numbers the gap is unmeasured, because the DP checkpoints need mujoco-py, which does not build here.

**Evidence.** Raw data: [`results/tool_hang_*.csv`](results/).

| Measurement | Value |
|---|---|
| Hook insertion at first credit, all 200 PH demos | 5.0–9.9 %, median 5.8 % (threshold > 5 %) |
| Wrench speed at first credit | median 0.26 m/s (163/200 > 0.1 m/s) |
| Wrench height above its last saved height at first credit | median 15 mm, max 73 mm |
| PH demos that lose credit after first credit | 43/200: 21 for > 0.25 s, 14 for ≥ 1 s, longest 3.6 s (`demo_50`) |
| From first credit, 2 s with every robot geom non-colliding ("ghost") | 185/200 credited. Of the 15 lost, 14 slid back to 2.1–5.0 % insertion, still touching the hook; 1 lost hook contact. |
| Same, with the robot frozen in place | 185/200 credited |
| **Control:** from each demo's last saved state, ghost 2 s | **200/200 credited** |
| Released BC-RNN (`tool_hang_ph_low_dim_epoch_2000_succ_14.pth`), 50 seeds, 700 steps, no early stop | any-step 9/50, final-step 7/50; 6/9 credited episodes lose credit later |

Per-step credit traces: [`figures/toolhang_transient_raster.png`](figures/toolhang_transient_raster.png), with its CSV.

- **Code.** `tool_hang.py`@c848ca8 L720–726: "check (5) … We ensure that it's at least 5% inserted". `_check_success` is L596–603 and the docstring is L660–669. No sub-check involves velocity or persistence.
- **Policy example.** BC-RNN episode 13 (seed 100013) is first credited at step 489 with 8.1 % insertion, which is where robomimic would stop and count a success. The pads touch the wrench again at step 533. At step 699 the wrench hangs off-axis: insertion 11.3 %, `hole_close` false. A re-run matches the logged credit trace on 700/700 steps. Frames: [`figures/policy_tool_hang_ep13_frames.png`](figures/policy_tool_hang_ep13_frames.png); trace: `figures/policy_tool_hang_ep13_trace.csv`.
- **Demo example.** `demo_60` is credited at saved state 451 with 8.1 % insertion. Left alone with the robot non-colliding, the wrench slides to 2.1 % and loses credit while still on the hook. See [`figures/toolhang_demo_60_credit_then_slide.png`](figures/toolhang_demo_60_credit_then_slide.png); the robot is drawn but non-colliding.

**Design-intent check.**
- The 5 % threshold is deliberate. The code comment states it, and `git blame` dates it to the task's introduction (`ad8c89f`, robosuite #394, May 2023).
- Settling and persistence are not in the code. The paper's description is "hang a wrench on the hook" (p. 4). The checker's own docstring says the tool is "hanging on its own".
- The demonstrations embody a persistence rule that evaluation drops. In every PH dataset the demo ends 4–5 saved states after the last onset of credit: Lift, Can and Square 200/200, Transport 194/200, ToolHang 185/200. robosuite's own collection script holds 10 steps (`scripts/collect_human_demonstrations.py`@c848ca8 L66–77). The final states pass the 2 s control in 200/200, so the data shows stable hangs while the score accepts unstable ones.

**Severity: medium.** It affects the hardest task's published ranking by up to the transient fraction.

**Confidence.** High for the mechanism and the demo counts. Medium for policy-level magnitude: one v0.1 checkpoint, 50 episodes, physics version shift.

**Reproduce:** `scan_demos.py tool_hang`, `continue_demos.py tool_hang first 2 hold,ghost`, `toolhang_components.py`, `continue_demos.py tool_hang final 2 ghost`, `policy_rollouts.py tool_hang …`, then `replay_policy_episode.py … 13`. Full commands are in [`repro/reproduce.ps1`](repro/reproduce.ps1).

---

## F2. Square: the "released" proxy is defeated by the nut's handle (NEW for NutAssembly; same class as robosuite #830)

**Claim.** `NutAssembly._check_success` treats "gripper site more than 4.24 cm from the nut's centre" as released. A nut is held by its handle 5.4 cm from that centre, so a policy that lowers the nut over the peg and never opens the gripper is credited.

**Why it matters.** Square (NutAssemblySquare) appears in robomimic, Diffusion Policy and most robomimic-based follow-ups. robomimic stops at first credit, so nothing ever checks that the nut was let go. An RL agent on the sparse or shaped reward gets the same reward for holding as for releasing.

**Evidence.** Raw data: [`results/square_*.csv`](results/).
- **Code.** In `nut_assembly.py`@c848ca8:
  - L638–640: `r_reach = 1 - tanh(10*dist)`, `objects_on_pegs = on_peg and r_reach < 0.6`, which means dist > 4.24 cm;
  - `on_peg` L366–379: |dx|, |dy| < 3 cm and nut centre < table + 5 cm.
  - In `square-nut.xml` L13–14, the handle geom is centred at x = 0.054 and spans 2.9–7.9 cm.
- **Constructed never-release** (`square_never_release.py`). Start from the last saved state in which both fingerpads touch the nut, just before the human lets go above the peg. Keep the gripper closed and move down 1.5 cm per step.
  - The unmodified checker credits the nut **while both pads hold it in 44/50 demos**.
  - The gripper site is 5.5–8.7 cm from the nut centre (median 6.7 cm).
  - The nut is 0.9–5.0 cm above the table.
  - See [`figures/square_demo_43_credited_while_held.png`](figures/square_demo_43_credited_while_held.png).
- **Prevalence today is low.**
  - PH demos: both pads touch the nut at first credit in 1/200. The "carry" continuation (close and lift 20 cm) removes credit in exactly that demo; the other 199 stay credited.
  - At first credit humans have already dropped the nut: speed median 0.93 m/s, 15.9 mm above rest.
  - From first credit, hold, open and away keep 200/200 credited after 2 s.
  - Released BC-RNN (`square_ph_low_dim_epoch_1850_succ_84.pth`): 35/50 any-step, 35/50 final-step, 0/35 with robot contact at first credit.

**Design-intent check.**
- The `r_reach < 0.6` term has existed since 2020 (`05a0adcf`, Yuke Zhu) and only makes sense as a "not still holding" condition. PickPlace uses it the same way.
- robosuite #830 (Sep 2026, open) reports that the PickPlace version fails for tall Milk and Cereal objects. It states that Can is rejected only because its grasp lands within 4.24 cm.
- PR #840 (open) adds `_check_grasp` to `pick_place.py` only. Master `5ce6643` still has `r_reach < 0.6` at `nut_assembly.py` L640.
- The task text is "pick a square nut and place it on a rod" (robomimic p. 3).

**Severity: low–medium.** The false positive is latent for imitation policies and reachable for RL or any never-release policy.

**Confidence: high.** The mechanism and the 44/50 result are verified. Prevalence comes from 200 demos and 50 policy episodes.

**Reproduce:** `scan_demos.py square`, `square_never_release.py 50`, `continue_demos.py square first 2`, `policy_rollouts.py square …`, `fig_square.py demo_43`.

---

## F3. ToolHang's "robot not touching the tool" check ignores the palm and finger bodies (NEW, low)

**Claim.** The docstring says "(1) the robot is not touching the tool (it is hanging on its own)", but the code tests only the two fingerpad geoms. At first credit in 52/200 PH demos the palm (hand collision geom) or a finger body is in contact with the wrench.

**Evidence.**
- **Code.** `tool_hang.py`@c848ca8 L660–680, where `robot_grasp_geoms` is `left_fingerpad` and `right_fingerpad` only.
- **Contacts at first credit** ([`results/tool_hang_contacts_first.csv`](results/tool_hang_contacts_first.csv)):

  | Geoms touching the wrench | Demos |
  |---|---|
  | palm | 42 |
  | finger body | 8 |
  | finger body + palm | 1 |
  | palm + link7 | 1 |

- The contact force on the wrench points down: median 12.0 N, 6.9× the wrench's 1.75 N weight. The maximum, 118 N, comes from penetrating soft contacts in saved states.
- **Effect.** Making the robot non-colliding leaves 46/52 of these credited after 2 s, against 139/148 demos without contact. The palm presses the wrench rather than supporting it. In BC-RNN, 4 of 9 first credits had non-pad robot contact.
- **Upstream.** robosuite `a5db306` (Aug 2024, "update tool hang success check to be more general to grippers") now checks all `important_geoms`, that is finger bodies plus pads, but still not the palm. The robomimic v1.4.1 datasets and v0.3 evaluation use the pad-only check. Under master's check, 9 of the 52 first credits would be refused; the 43 palm-only or link-only cases would still pass.

**Design intent.** The docstring states the intent explicitly. The upstream change shows maintainers regard finger contact as touching, but it was framed as gripper generality, not a bug.

**Severity: low**, because removing the robot does not measurably change the outcome. **Confidence: high.**

---

## Context, controls and honest nulls

- **Can.** At first credit:
  - no robot contact (0/200);
  - the can is still falling, median 0.83 m/s;
  - no demo loses credit.
  - The PickPlace proxy problem is already documented in robosuite #830, so it was not pursued.
- **Square early credit is harmless in practice.** See F2. The live-step reproduction rate is 194/200.
- **Transport.**
  - The check is "payload touches the target-bin floor AND trash touches the trash-bin floor" (`models/objects/group/transport.py`@c848ca8 L161–174), with no release condition. Bin walls enclose the floor slab (`composite/bin.py`), so outside contact is not possible.
  - Humans drop both objects: 0/200 robot contact at first credit.
  - 31/200 demos lose credit for 1–23 steps as the hammer bounces, and all regain it.
  - BC-RNN (`transport_ph_low_dim_epoch_1000_succ_78.pth`): any-step 15/30, final-step 15/30; credit lost then regained in 2 (episodes 16 and 21); no robot contact at first credit.
  - No false positive found.
- **Lift.** The cube is held at credit in 200/200 by design ("lift").
- **Labels.** All 251,741 non-final `rewards` reproduce from saved states. Every demo's last transition is labelled by stepping the last action after a robosuite hard reset (`dataset_states_to_obs.py` L100–110):
  - In ToolHang, 9/200 demos store `r = 0` at the last transition, although the last 4–5 saved states are credited and our re-steps credit it.
  - The stored final `next_obs` gripper is 4–5 mm more closed than the last state despite an "open" command. For `demo_146`: 35.3 mm stored, 39.6 mm last state; our gripper-reset re-step gives 34.1 mm and a replayed-state re-step 39.7 mm. This is consistent with the gripper's command ramp restarting at 0 after the hard reset.
  - The zero labels themselves did not reproduce under MuJoCo 2.3.7, and over all 200 demos the stored value is not systematically closer to either re-step (102/200). **Lead, not a finding.**
- **Discarded intervention.** Teleporting the arm to its frame-0 pose ("away") collided with the assembled frame in 150/200 ToolHang continuations, so ToolHang uses the "ghost" test instead (robot collisions off). The raw away/hold file is kept as `results/tool_hang_continue_first_hold_away.csv`.

---

## Novelty search log (18 Dec 2026)

**GitHub issues and PRs, via `gh search issues` with PRs included, open and closed.**

`ARISE-Initiative/robosuite`:

| Query | Hits |
|---|---|
| check_success | 0 |
| success grasp | 0 |
| r_reach | **#830** (open), **#840** (PR, open), #454 |
| NutAssembly success | 0 |
| nut peg success | 0 |
| ToolHang success | 0 |
| tool hang | #841, #799, #637, #755, #394 |
| transport success | 0 |
| PickPlace success | 0 |
| terminate_on_success | #630 |
| false positive success | 0 |
| success while holding | 0 |
| fingerpad | #876, #840, #605, #124 |

- #830 and #840 cover PickPlace only: F2's mechanism class, a different environment.
- #841 is a v1.5 observation-order lag; it does not apply to v1.4.1.

`ARISE-Initiative/robomimic` (queries: success, terminate_on_success, check_success, grasp, square nut, tool hang, transport, rollout success, dones, reward label). Hits were #19, #157, #178, #278, #291 and others, all about reproducibility or installation. None concern the checker.

`real-stanford/diffusion_policy` (queries: max reward, success rate, terminate, transient, tool_hang, square, transport success, evaluation success). Hits were #109, #72, #93, #129 and others, none on the checker or the scoring rule.

GitHub-wide queries:
- These returned 0: `_check_tool_on_frame`, `ToolHang _check_success`, `tool_hang success fingerpad`, `NutAssembly _check_success grasp`, `on_peg r_reach`, `nut assembly success while holding`, `robomimic terminate_on_success transient`, `robomimic success detector`, `TwoArmTransport _check_success`, `payload_in_target_bin`, `tool hang success`, `square nut success`, `success while grasping`, `placed while grasping`.
- `ToolHang` returned MinghaoFu/lewam#14, DexForce/EmbodiChain#1263 and ShuangLI59/unified_video_action#26, all on versions or rendering.

**Web** (five searches):
- ToolHang fingerpad false positive;
- Square r_reach;
- robomimic demos ending after success / DP max reward;
- "tool hang" inserted threshold transient;
- NutAssembly held-nut success.

No report of F1–F3 was found.

**Papers.**
- SimAudit (arXiv 2611.25179): full text checked. It covers RoboTwin and RoboCasa and does not mention robosuite, robomimic or any of these five tasks.
- Jiang et al. (arXiv 2606.04233): robosuite appears only as a citation; none of these tasks are audited.
- robomimic paper (arXiv 2108.03298v2): task text and protocol quoted above.
- LIBERO #149/#157: a robosuite derivative with different BDDL predicates, not these checkers.

**Classification.** F1 and F3 are NEW. F2 is NEW for NutAssembly; robosuite #830 documents the same proxy in PickPlace. The general class of transient success under any-step scoring is documented for other suites (SimAudit; this project's Meta-World and Push-T studies), not for robomimic.

---

## Files

- `repro/`: `common.py`, `scan_demos.py`, `continue_demos.py`, `toolhang_components.py`, `toolhang_contacts.py`, `square_never_release.py`, `policy_rollouts.py`, `replay_policy_episode.py`, `final_label.py`, `fig_toolhang.py`, `fig_square.py`, `render.py`, `summarize.py`. Run them in the order given in `reproduce.ps1`; environment setup is in `setup_env.ps1`.
- `results/`:
  - per-demo CSVs and per-state NPZ for each task;
  - continuation CSVs;
  - policy episode CSVs and per-step NPZs;
  - final-label CSVs.
- `figures/`: plain MuJoCo renders at 2,012–3,024 px wide, the raster PNG and the CSVs behind them. No video.

**Kept on D: for reproduction:**
- `<data>\envs\robomimic` (2.4 GB venv);
- `<data>\downloads\robomimic\data` (614 MB, five PH low_dim datasets);
- `<data>\downloads\robomimic\ckpt` (39 MB, five BC-RNN checkpoints).

**Deleted:** the uv cache, the git clones of robosuite, robomimic and diffusion_policy used for line citations (the commits are given above), the downloaded paper PDFs, and the scratch logs.
