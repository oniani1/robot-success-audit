# ALOHA Insertion: how success is awarded

Reviewer: act-insertion (one of six discover hunters). Date: 18 December 2026.
Scope: ACT's `InsertionTask` and gym-aloha `AlohaInsertion-v0`, the sister task of the ACT Transfer Cube study (`audit/act-transfer/REPORT.md`).
Everything I wrote is in this folder. Downloads are in `<data>\downloads\act-insertion\` and per-step traces in `<data>\runs\act-insertion\`. I reused the `act-lerobot` venv read-only.

## 1. Verdict

**The insertion check is sound for what the published policy and demonstrations actually do, but not by construction.**

- **What it rewards.** Reward 4 means a peg corner touches the pin face. That face sits 20 mm inside each mouth of the socket tube, and 20 mm is the full depth the tube allows. The peg can be tilted by up to about 47°. Credit is given at a single control sample:
  - ACT takes the maximum reward over the episode.
  - gym-aloha and LeRobot terminate at the first 4.
- **Published policy.** I ran `lerobot/act_aloha_sim_insertion_human` on all 500 of the card's seeds for 500 steps with no termination.
  - 104 episodes were credited.
  - **101 of the 104 (97.1%, 95% CI 91.9–99.0) kept the peg in the socket, in mid-air,** from the first credited step to step 500. The result is the same at depth thresholds of 10, 15 and 19 mm (101/101/100).
  - The other three:
    - one dropped the peg after credit;
    - one released the socket onto the table, with the peg still in;
    - one was credited too late to judge.
  - This is the insertion twin of the transfer-cube result (97.6%).
- **Gap 1: no table or grasp check (NEW).** Stages 2 and 3 forbid table contact, but reward 4 has no table or grasp condition.
  - A scripted right arm pushes the peg into a socket that is still lying where it fell. The left arm never moves.
  - It earns full success on 19 of 20 layouts. Its reward jumps from 0 straight to 4.
  - This contradicts the stated intent: "pick up the socket and peg ... insert in mid-air" (ACT paper, gym-aloha README), and "inserted into the socket held by the other robot arm" (model card).
  - The published policy touches this gap once in 104 credits. In seed 1333 the left arm had let go of the socket 33 steps earlier, the socket hanging on the peg, when credit came. It hit the table one step later.
  - The demonstrations never do (0/20).
- **Gap 2: pin contact flickers after credit (NEW-QUANTIFICATION).** Only 72 of 104 credited episodes have reward 4 at their last step, although 103 are still inserted. Final-step or hold-on-contact rules, the usual fix proposals, would fail real insertions.
- **Already documented.** These have been reported before and I add independent numbers:
  - shallow, tilted credit at a corner;
  - 400 vs 500 steps;
  - the checkpoint's `eval_info.json` being the Transfer Cube file.

  The card's 20.6% itself reproduces: 92/500 = 18.4% (CI 15.2–22.0).

## 2. Findings, ranked

### F1 (NEW, medium severity, high confidence): reward 4 drops the off-table and grasp conditions

**Claim.** An insertion into a socket that never leaves the table, and that the other arm never touches, earns full success. Reward 4 is reached directly from 0.

**Code** (identical in both):
- ACT 742c753 `sim_env.py:223-228`.
- gym-aloha 0.1.1 `tasks/sim.py:211-218`.

```python
if touch_left_gripper and touch_right_gripper and (not peg_touch_table) and (not socket_touch_table): reward = 2  # grasp both
if peg_touch_socket and (not peg_touch_table) and (not socket_touch_table): reward = 3                         # peg and socket touching
if pin_touched: reward = 4                                                                                     # successful insertion
```

**Possibility proof** (`repro/scripted_on_table.py`).
- **Pipeline:** ACT's own scripted-demo pipeline: a mocap rollout, then a joint replay in the real `gym_aloha/AlohaInsertion-v0` with the same seed.
- **Script:** the right arm grasps the peg exactly as ACT's `InsertionPolicy` does, then slides it into the mouth of the socket where it lies. The left arm keeps its start pose.
- **Results** (seeds 2000–2019):

| Measure | Result |
|---|---|
| Layouts credited | 19/20 |
| Socket touching the table at first credit | 17/19 |
| Left arm ever touched the socket | 0/20 |
| Socket centre height after settling | 22.0–22.2 mm (its resting height) |
| Rewards 1–3 | never occur: 0 of 8,000 steps; the reward goes 0 → 4 |
| Peg still in at step 400 | 19/19 |

The run is deterministic: two runs gave identical counts. See `figures/fig3_scripted_on_table_credit_seed2000.png` and `data/scripted/`.

**In the wild.** Of the published policy's 104 credits:
- 0 had table contact at the credited step;
- 101 had both objects in contact with their arms.

The exception is **1333**.
- The left arm last touched the socket at step 401.
- The socket then hung on the peg held by the right arm.
- Credit came at step 434, after LeRobot's 400-step horizon, so only ACT's 500-step protocol counts it.
- The socket hit the table at step 435.
- Reward 4 continued for 14 steps while it lay there. The peg stayed 19 mm in, held by the right arm, to step 500.

The model card's success definition ("inserted into the socket held by the other robot arm") is not met at the credited moment. The demonstration replays show 0 such cases in 20.

**Design intent.** Three sources say the socket is picked up; the code doesn't check it.
- ACT paper §V-A: "For the simulated task Bimanual Insertion, the left and right arms need to pick up the socket and peg respectively, and then insert in mid-air so the peg touches the 'pins' inside the socket."
- gym-aloha 0.1.1 README: the same sentence.
- LeRobot model card (@33259aa, `README.md:45`): "Each episode marks a success if the peg is successfully picked by one robot arm and inserted into the socket held by the other robot arm."

The lower stages show the designers meant "off the table"; stage 4 simply omits it. For imitation from these demonstrations this rarely matters. For RL on the staged reward, or for any policy that finds the shortcut, success would not mean the described task.

**Fix.** Make reward 4 require `not peg_touch_table and not socket_touch_table` and both grasps (`touch_left_gripper and touch_right_gripper`), mirroring stage 2.

**Novelty.** No source found. The *action-chunking-blackout* paper draft (GitHub, Nov 2026, `paper/arxiv/main.tex:419`) lists the reward stages without noting the gap. See §6.

### F2 (NEW measurement, low severity, high confidence): run past first credit, the published policy almost always keeps the peg in

**Claim.** 101 of 104 credited episodes are sustained insertions with the assembly in mid-air.

**Definition of "sustained".** After first credit, all of the following hold:
- the peg touches the pin, or its deepest corner is within 5 mm of the pin face, for ≥ 25 consecutive control steps (0.5 s);
- the same holds at step 500;
- neither object touches the table at step 500.

**The three exceptions:**
- **1158 (peg dropped).** Credited at step 393, 7 steps before LeRobot's horizon. The peg stays at depth for 92 consecutive steps, with its last pin contact at step 460. Then the right gripper loses contact (last contact at step 462), and the peg falls out and hits the table at step 495. Both official protocols count it as a success (`figures/fig2_policy_drop_after_credit_seed1158.png`).
- **1333 (socket dropped, peg still in).** See F1.
- **1072.** First credited at step 482, so 0.5 s cannot be observed. It is still inserted at step 500.

**Overall.**
- With the peg still inserted at step 500 as the only test: 102/104 (98.1%, CI 93.3–99.5).
- Drops after credit: 2/104 (1.9%, CI 0.5–6.7).
- Credited, then withdrawn while both objects were still held: 0.
- Every credit that dwells is at full depth from the credited step itself: 0 steps from first credit to stable insertion, in 103/103.

**Demonstration replays.** 20/20 credited replays are sustained (§5).

**Comparison with Transfer Cube** (`audit/act-transfer` §4): 123/126 = 97.6% sustained, with 3 drops. Insertion credit is equally trustworthy for the published ACT checkpoint. Unlike the cube, credit does not come early: the peg is already fully in at the credited step, not still being handed over.

**Reproduce:** `repro/eval_insertion.py` (500 steps) → `repro/classify_insertion.py`. Results table in §3; strip chart of all 104 credited episodes in figure 4.

**Novelty.** No evaluation I found looks past first credit for insertion. The blackout draft ends episodes at the first 4 (`main.tex:419`: "at which moment the episode ends").

### F3 (NEW-QUANTIFICATION, low–medium severity, high confidence): pin contact flickers after credit, so stricter rules mis-score real insertions

**Claim.** After first credit, peg–pin contact switches on and off: a median of 8 separate contact bouts. Reward 4 holds on a median 93% of post-credit steps (IQR 59–97%, minimum 4%).
- 103 of 104 credited episodes are still inserted at step 500, but only 72 have reward 4 there.
- Even a typical sustained episode reads reward 2 half a second after credit (`figures/fig1_policy_typical_sustained_seed1037.png`).

**Alternative rules on the same 500 rollouts** (`data/policy/alternative_rules.json`):

| Rule | 400 steps | 500 steps |
|---|---|---|
| Official: reward 4 at any step | 92 (18.4%) | 104 (20.8%) |
| Reward 4 at the final step (TD-MPC2-style) | 81 (16.2%) | 72 (14.4%) |
| ≥ 10 consecutive reward-4 steps (gym-aloha #4 proposal, cube) | 87 (17.4%) | 99 (19.8%) |
| ≥ 25 consecutive reward-4 steps | 50 (10.0%) | 86 (17.2%) |
| Reward 4 at any step and peg corner ≥ 10 mm in at the end | 92 (18.4%) | 103 (20.6%) |
| Reward 4 at any step and peg corner ≥ 15 mm in at the end | 92 (18.4%) | 103 (20.6%) |

**Interpretation.**
- The official number overstates lasting insertions by about 1 episode in 500.
- A final-step rule would understate them by 6 points at 500 steps.
- A 0.5 s hold-on-contact rule would halve the 400-step score.
- Scores taken under different rules are not comparable. Any "make credit stick" fix for insertion should test peg pose, depth and both grasps at the end, not continuous pin contact.

**Novelty.** gym-aloha #4 (2024) proposes hold rules for Transfer Cube only. I found no insertion numbers.

### F4 (ALREADY-DOCUMENTED, replicated, low severity): credit is a corner at the pin face; the peg may be tilted ~45°

**Geometry** (`repro/geometry_probe.py` → `data/geometry/geometry_probe.json`; XML `bimanual_viperx_insertion.xml:8-23`, pin at line 22):
- The socket is four 4 mm plates forming a 120 mm square tube, open at both ends, with a 36 mm clear bore.
- The pin is an 80 × 20 × 20 mm box centred in the tube, so each pin face is 20.0 mm inside its mouth.
- The peg is 120 × 20 × 20 mm.

**What first contact needs.**
- An axial peg first touches the pin at exactly 20.0 mm depth, for every lateral offset the bore allows (±8 mm in y and z).
- A peg yawed by up to 38° can touch the pin face with a corner while touching no wall. Combined pitch and yaw reach further: in practice, 44.6° with no wall contact.
- Contacts appear only on overlap (margin 0, timestep 2 ms, MuJoCo 2.3.7).

**Published policy at first credit:**
- deepest corner 20.0–21.7 mm in (median 20.45; up to 1.3 mm of soft penetration into the pin);
- end-face centre 10.4–19.75 mm in;
- tilt median 16.3°, max 47.0°.

**Demo replays:** tilt median 20.7°, max 44.0°.

**Arbitrary boundary at extreme tilt.** Three uncredited failures (1041, 1190, 1307, max reward 3) jammed the peg at about 44° with a corner 19.1–20.0 mm into the bore, beside the pin face (in the 8 mm side gap; end-face centre 11–12 mm off-axis). That is the same state as the most-tilted credited episodes: 1116 has its corner at 20.0 mm and its centre 10.2 mm off-axis. Whether such a pose scores depends on which side of the pin face's 20 mm edge the corner lands.

**Design intent.** The paper says "The clearance is around 5mm in the insertion phase"; the model leaves 8 mm per side (16 mm total). The credit fires at the deepest point the geometry allows, so it is not shallow relative to the model. It is lenient on alignment.

**Novelty.** Already documented by the blackout draft (`main.tex:421`): "deepest corner of the peg is 2.00 to 2.13 cm inside the tube, and the peg is tilted by 4 to 44 degrees (median 15)". My numbers replicate it on different seeds (n = 104 vs 42). The 5 mm vs 8 mm clearance mismatch and the tilt boundary look new but are minor.

### F5 (ALREADY-DOCUMENTED, new numbers, low severity): LeRobot scores 400 steps on 500-step demonstrations

**Horizons.**
- ACT uses `episode_len` 500 for `sim_insertion_human` (`constants.py:30`) and takes the maximum reward over it (`imitate_episodes.py:160,227,288,295`).
- LeRobot 0.3.3 uses 400 (`envs/configs.py:49`) and terminates on `terminated` (`scripts/eval.py:170-191`).
- gym-aloha sets `terminated = is_success = reward == 4` (`env.py:180`). Its own registration default is 300 steps (`__init__.py:6`).

**Effect.**
- Policy: 92 vs 104 credits. 12 credits come only after step 400 (at steps 401–482). A further 6 fall in the last 0.5 s before step 400 (1099, 1158, 1228, 1267, 1302, 1492), and LeRobot's protocol sees nothing after them. 1158 is the peg drop of F2.
- Demo replays: 6 of 20 reach the pin only after step 400 (at steps 419–466).

**Novelty.** HF model discussion #1 (2025-02-12: "It improves the success rate to 23.2%"), the `bobbyzare/vla-robustness-aloha` README (2026-10-17), and the `IliaLarchenko/dot_bimanual_insert` card.

### F6 (ALREADY-DOCUMENTED, low severity): the checkpoint's per-episode evidence is the Transfer Cube file; the 20.6% itself reproduces

- **The file.** `eval_info.json` in `lerobot/act_aloha_sim_insertion_human` is byte-identical (sha256 `566d1661…`) to the one in `act_aloha_sim_transfer_cube_human` @9e93545.
  - It is the same file at every commit that carries it: 04be2f0, 1d72322, 2bd896d, 33259aa, and main e133f1d.
  - It reports `pc_success` 83.0, while the card says 20.6.
- **The caveat text.** The card's caveat (`README.md:66`) is also the cube text: "success is registered as soon as the second arm's gripper makes antipodal contact with the cube".
- **Our rerun** of the card's stack: LeRobot 0.3.3, gym-aloha 0.1.1, MuJoCo 2.3.7, the card's 500 seeds 1000–1499, 400 steps.
  - **18.4% (92/500, 95% CI 15.2–22.0)**, consistent with 20.6%.
  - The blackout draft got 41/200 on seeds 0–199.
  - Independent retrainings report 8–14% (LeRobot #2605, ACT #18).
- **Novelty.** Already documented:
  - HF model discussion #3 (2025-05-10, open, three users, no maintainer reply);
  - `aws-samples/sample-rfm-simulation-on-aws` PR #66;
  - blackout draft `main.tex:419`.

  The copied caveat text appears undocumented but is trivial.

### F7 (clean negative, high confidence): no other route to the pin, and the ordered-pair check never misses

**Through the wall.**
- Statically, the pin is touched only after 12.5 mm of peg–wall overlap.
- Dynamically (gravity off, equal and opposite forces on peg and socket), the contacts are soft:
  - a 10 N squeeze pushes the peg 1.7 mm into the 4 mm wall;
  - a 100 N step squeeze, or an impact at ≥ 5 m/s, tunnels it through to the pin;
  - impacts at 2 m/s or less do not.

**Policy speeds.**
- The policy's peg never exceeds 1.29 m/s in 496 of 500 episodes, and 0.80 m/s in any credited one.
- The four exceptions (1243, 1346, 1359, 1449) are all uncredited. In each, the peg **fell through the table mesh** around step 183–202 and was in free fall (z ≈ −171 to −193 m at step 500).
- That is a separate physics glitch in 0.8% of episodes. It makes those episodes unwinnable; it is not a credit path.

**Contact order.** The reward looks up the ordered pair `("red_peg", "pin")`. Both are boxes, and MuJoCo orders same-type pairs by geom id; `red_peg` is declared first.
- I logged unordered contacts too: 0 peg–pin contacts in the reversed order in 250,000 policy steps and 25,000 replay steps.
- Entry from either mouth gives the same ordered pair.

### F8 (minor documentation mismatches, very low severity)

The gym-aloha 0.1.1 README says reward 3 needs the peg "aligned with and touching the socket". The code checks wall contact only (`sim.py:215`). It also says items "start at a random position and angle", but `sample_insertion_pose` (`utils.py`) uses identity quaternions.

## 3. Published-policy results

**Setup.**
- **Checkpoint.** `lerobot/act_aloha_sim_insertion_human` @33259aa, the last legacy-format commit before the processor migration.
  - `model.safetensors` sha256 `ad37bb2e9e341338…`.
  - Loaded `strict=True`, and every value checked equal to the file.
  - Config is the repo's `config.json` with `pretrained_backbone_weights: null` (no ImageNet download), parsed with draccus. LeRobot 0.3.3's `from_pretrained` reopens a NamedTemporaryFile, which Windows forbids.
- **Stack.** The `act-lerobot` venv from the Transfer Cube study (`audit/act-transfer/published/env_versions.txt`): LeRobot 0.3.3, gym-aloha 0.1.1, MuJoCo 2.3.7, torch 2.7.1+cu126.
- **Protocol.**
  - `gym.make('gym_aloha/AlohaInsertion-v0', obs_type='pixels_agent_pos', max_episode_steps=500)`.
  - LeRobot's `preprocess_observation` and `select_action`; chunk 100, no temporal ensembling.
  - **All 500 steps, ignoring `terminated`.**
  - Only the top camera is rendered (validated in `audit/act-transfer/published/check_top_only.txt`).
  - The card's seeds 1000–1499, run as four blocks of 125 with at most two worker processes at a time.
- **What was logged every control step:** reward; contacts (peg–pin in either order, peg–walls, table, each arm, the two fingers the reward checks); full `qpos`. Any frame can therefore be re-rendered exactly.
- **Determinism.** 17 seeds were run twice (a 400-step partial run, `data/policy/determinism_check.json`).
  - Success and max reward agree 17/17, with first credit within ±3 steps.
  - States are not bit-identical: they diverge at the 100-step chunk boundaries (GPU/render noise, as in the cube study).

| | Published ACT insertion policy (500 episodes, 500 steps each) |
|---|---|
| **LeRobot protocol success** (reward 4 by step 400 = terminate-on-first-4) | **92/500 = 18.4%** [15.2, 22.0] |
| ACT protocol success (max reward over 500 steps) | 104/500 = 20.8% [17.5, 24.6] |
| Model card (500 episodes) | 20.6% (its per-episode file is the cube's; F6) |
| Max reward by step 400: 0 / 1 / 2 / 3 / 4 | 53 / 73 / 33 / 249 / 92 |
| **Sustained insertion in mid-air** among the 104 credited | **101 (97.1%** [91.9, 99.0]) |
| …same with corner threshold 10 / 15 / 19 mm | 101 / 101 / 100 |
| …same with end-face-centre depth ≥ 15 mm (penalises tilt) | 88 |
| Peg still inserted at step 500 (any support) | 103 (102 with ≥ 0.5 s observable) |
| Credited, then withdrawn while both objects held | 0 |
| **Dropped after credit** | **2** [0.5, 6.7]%: 1158 (peg fell, step 495); 1333 (socket released onto the table, peg still in) |
| Credited too late to observe 0.5 s | 1 (1072, step 482; still inserted at 500) |
| Steps from first credit to stable insertion | 0 in 103/103 that dwell |
| First credit step, min / median / max | 258 / 340 / 482 |
| Credited after step 400 / within the last 0.5 s before it | 12 / 6 |
| Peg or socket touching the table at the credited step / at any reward-4 step | 0 / 1 episode (1333, 14 steps) |
| Both objects touching their arms at the credited step | 101 (1197 and 1431: peg momentarily untouched; 1333: socket released 33 steps earlier) |
| Reward 4 at step 500 / still inserted at step 500 | 72 / 103 |
| Pin-contact bouts after credit, median; share of post-credit steps at reward 4, median (IQR) | 8; 93% (59–97%) |
| Deepest corner at first credit (mm), min / median / max | 20.0 / 20.45 / 21.7 |
| Peg–socket tilt at first credit (°), median / max | 16.3 / 47.0 |
| Peg–pin contacts missed by the ordered check | 0 |
| Peg fell through the table (uncredited) | 4 (0.8%) |

Files:
- `data/policy/human500_episodes.csv` (one row per episode);
- `human500_summary.json`;
- `human500_steps.csv.gz` (per step: reward, pin contact, depth, tilt, table and grasp contacts, heights);
- `raw_eval_rows/` (the evaluator's own CSVs);
- `repro/report_numbers.py` prints every number in this section from those files.

Figures 1, 2 and 4.

## 4. Geometry in brief

| Quantity | Value |
|---|---|
| Socket tube length / clear bore / wall thickness | 120 mm / 36 mm / 4 mm |
| Pin (box, same body as the walls) | 80 × 20 × 20 mm, centred; faces 20.0 mm inside each mouth |
| Peg | 120 × 20 × 20 mm, 50 g |
| Axial depth at first pin contact | 20.0 mm at every lateral offset (±8 mm) |
| Max tilt that reaches the pin with a corner | 38° in a pure-yaw probe with no wall contact; in practice up to 44.6° with no wall contact (1357) and 47.0° with (1431). 48/104 credits had peg–wall contact at the credited step |
| Static wall overlap needed to touch the pin through a wall | 12.5 mm |
| Squeeze penetration into a wall: 1 / 10 / 100 N | 0.17 / 1.68 mm / tunnels to the pin |
| Impact speed that tunnels to the pin | ≥ 5 m/s (2 m/s does not); policy max 1.29 m/s, 0.80 m/s in credited episodes |
| Contact parameters (as compiled) | margin 0; solref 0.01 1; solimp 2 1 0.01 (MuJoCo clamps impedance to 0.9999) |

ACT's scripted demonstrations stop the grippers 10 cm apart (`scripted_policy.py:127-147`). That puts the peg tip exactly at the pin face, so the task was designed for "just touching" the pin.

## 5. Demonstrations

**Dataset.** `lerobot/aloha_sim_insertion_human` @cc571a3: 50 × 500 frames, 2.9 MB parquet plus an 88 MB AV1 video, at `<data>/…/act-insertion/dataset_cc571a3`. The dataset stores joint states and actions but no object poses.

**Method** (`repro/replay_demos.py`).
- Pose estimation: I estimated each demo's initial peg and socket (x, y) from frame 0 of its video. A quadratic pixel→table map was fitted on gym-aloha's own reset renders; held-out error was median 0.53 mm, max 1.48 mm.
- Replay: the recorded actions were replayed open loop for 500 steps, logging exactly what the policy run logs.

**Fidelity.**
- Arm joints are reproduced: median per-episode p99 error 0.008 rad (`data/demos/replay_fidelity.json`).
- Object outcomes are only partly reproduced. The final top-camera frame matches the recording (red and blue IoU ≥ 0.7) in 21/50 (`replay_vs_video.json`). Several replays lose the peg the recording kept.
- So the demos' own success rate is **not** recovered. 20/50 replays earn credit.

**What the 20 credited replays show** (`data/demos/demos_summary.json`, figure 5):
- **20/20 sustained insertions**, 0 with table contact while at reward 4;
- tilt at credit median 20.7°, max 44°;
- the same pin-contact flicker: reward 4 at step 500 in 16/20, still inserted in 20/20;
- 6/20 first reach the pin after step 400.

The teacher behaves like its student. Credit is followed by a lasting insertion, and the shortcut of F1 is absent.

## 6. Novelty search log

**GitHub, searched with `gh`:**
- huggingface/gym-aloha: all 29 issues and PRs.
  - #4 (Transfer Cube success registration, 2024, open) never mentions insertion, pin or peg.
  - No other issue concerns success.
- huggingface/lerobot: searched "insertion success", "insertion reward", "insertion pin", "AlohaInsertion", "eval_info insertion", "act_aloha_sim_insertion", "insertion 20.6", "aloha insertion terminate".
  - #2605 is about performance; one comment reports 8% vs 20% on insertion.
  - #1424 reports 14%, and its log shows `episode_length: 400`.
  - #2221 is a usability question.
  - None concerns the success check.
- tonyzhaozh/act: searched "insertion", "insertion success", "insertion reward", "pin peg".
  - #18, #20 and #24 are about reproduction rates (14%, 10→50%, 22–26%).
- A delegated search also covered act-plus-plus and code search for `pin_touched` / `peg_touch_pin`.

**Hugging Face:**
- `lerobot/act_aloha_sim_insertion_human` discussions:
  - #1 "Should episode_length be increased to 500?" (2025-02-12): F5.
  - #3 "Is the eval_info.json correct?" (2025-05-10, open): F6.
  - #4 and #5 are metadata and migration.
- Dataset discussions #1–#4: conversion, video layout, "How is the data being collected?", and a data-quality audit of joint spikes. None concerns the success check.

**Papers and web** (delegated search, 16 queries; quotes verified where marked ✔):
- ACT, arXiv 2304.13705, §V-A ✔ via ar5iv: "pick up the socket and peg respectively, and then insert in mid-air so the peg touches the 'pins' inside the socket. The clearance is around 5mm in the insertion phase." Table I ✔: ACT Insert 32 (scripted) | 20 (human). The paper never defines how long the insertion must last or whether objects may touch the table.
- *action-chunking-blackout* paper draft, GitHub `Jadiouo/action-chunking-blackout`, `paper/arxiv/main.tex`, Nov 2026 ✔ (I fetched and read lines 165, 419–421):
  - "Reward 4 is therefore a contact event and not a check that the peg is fully seated";
  - deepest corner 2.00–2.13 cm, tilt 4–44° (median 15);
  - notes the 83.0% eval_info;
  - ends episodes at first credit.
  - Covers F4 and F6. Does not cover F1, F2 or F3.
- `aws-samples/sample-rfm-simulation-on-aws` PR #66 (2026-11-02): "byte-identical eval_info.json" (F6).
- `bobbyzare/vla-robustness-aloha` README (2026-10-17) and `IliaLarchenko/dot_bimanual_insert`: 400 vs 500 steps (F5).
- Papers that report ALOHA-sim insertion but say nothing about the check:
  - AWE 2307.14326 ("insert the peg into the socket mid-air");
  - InterACT 2409.07914;
  - BiKC 2406.10093 and BiKC+ 2601.12116;
  - ARP 2410.03132;
  - Imaginative Coordination 2507.11296;
  - GridS 2605.11817;
  - FLOWER 2509.04996;
  - BEAST 2506.06072;
  - GPA-RAM 2504.19683;
  - MSACT 2605.00475.
  - No ALOHA-sim insertion results were found for VQ-BeT, BAKU or Bi-ACT.
  - Several of these papers state 400-step horizons for insertion.

**Classification:**

| Finding | Status |
|---|---|
| F1 reward 4 has no off-table/grasp check; on-table insertion credited (and one natural ungrasped credit) | **NEW** |
| F2 post-credit fate of the published policy (97.1% sustained, 2 drops) | **NEW** measurement |
| F3 pin-contact flicker; alternative rules mis-score | **NEW-QUANTIFICATION** (hold-rule idea: gym-aloha #4, cube only) |
| F4 corner credit at 20 mm, tilt ≤ ~47°; arbitrary boundary at extreme tilt | ALREADY-DOCUMENTED (blackout draft); replicated; boundary new, minor |
| F5 400 vs 500 steps | ALREADY-DOCUMENTED (HF #1 and others); new numbers |
| F6 eval_info.json is the cube file | ALREADY-DOCUMENTED (HF #3, aws PR #66, blackout) |
| F7 no wall, tunnelling or ordering loophole; 0.8% pegs fall through the table | NEW (negative); the table fall-through was not searched |
| F8 README mismatches; paper's 5 mm clearance vs 8 mm per side | NEW (minor) |

## 7. What I couldn't check

- **No scripted-data checkpoint.** `lerobot/act_aloha_sim_insertion_scripted` does not exist (Hub API 401, as for the cube). ACT released no simulation weights.
- **The current stack is untested.** That stack is LeRobot ≥ 0.4, gym-aloha ≥ 0.1.2 and MuJoCo 3.x with main @e133f1d. Contact behaviour, including the soft wall contacts of F7 and the table fall-through, may differ in MuJoCo 3.
- **Per-seed outcomes are not bit-reproducible.** Rates are. The card's per-seed results are not published (F6), so per-seed agreement with the card cannot be checked.
- **The demos' true outcomes are unknown.** Open-loop replay from image-estimated poses reproduces the arms but not every grasp. The 20 credited replays are a sample of plausible demo endings, not necessarily the recorded ones.
- **F1 has no learned-policy test.** I showed the on-table shortcut with a scripted controller and one natural instance only. I did not train a policy (e.g. RL on the staged reward) to see whether one would find it.
- **No MP4.** Frames only.

## 8. Files and cleanup

- `REPORT.md` (this file) and `findings.json`.
- `repro/`:
  - `eval_insertion.py`: policy run;
  - `classify_insertion.py` and `insertion_geometry.py`: classification;
  - `extra_policy_stats.py`: alternative rules and events;
  - `report_numbers.py`: prints §3;
  - `determinism_check.py`;
  - `geometry_probe.py`;
  - `scripted_on_table.py`: F1;
  - `replay_demos.py`, `replay_fidelity.py`, `replay_vs_video.py`: demonstrations;
  - `render_frames.py`, `plot_strips.py`: figures.
- `data/`: `policy/`, `demos/`, `scripted/`, `geometry/`. Classified CSV and JSON files, per-step CSVs, and the replay and scripted NPZ traces (6 MB and 2 MB).
- `figures/`:
  - fig1 typical sustained episode (1037);
  - fig2 drop after credit (1158);
  - fig3 scripted on-table credit (2000);
  - fig4 strip chart of all 104 credited policy episodes;
  - fig5 strip chart of the 20 credited demo replays;
  - the raw CSV behind each figure (`fig*_data_*.csv`).

  The frame figures are 1600 × 1200. The close-ups draw the socket 22% opaque and the pin yellow (display only; stated on each panel). The top-camera panels are unedited.

**Kept on D:** (large, reusable)
- `<data>\downloads\act-insertion\hub\human_33259aa\model.safetensors`: 207 MB checkpoint, plus configs, card and eval_info at 33259aa and e133f1d.
- `<data>\downloads\act-insertion\dataset_cc571a3\`: 91 MB dataset, plus 100 extracted PNG frames.
- `<data>\runs\act-insertion\`: 69 MB per-step policy traces (`human500_{a,b,c,d}.npz`) and logs; `partial400/` is the first, abandoned 400-step run, kept for the determinism check.
- `<data>\downloads\act-insertion\prior-art\blackout_main.tex`: the fetched paper draft, 100 KB.

No temporary files remain. No existing project file was modified.

## Appendix: reproduce

Run in Git Bash from this folder. `$PY` = `<data>/envs/act-lerobot/Scripts/python.exe`; `$R` = `<data>/runs/act-insertion`.

```bash
# policy, full 500 steps, no termination (≈ 5-10 s/episode/worker on the shared RTX 3080; startup 1-5 min)
export OMP_NUM_THREADS=1 AUDIT_TOP_ONLY=1 AUDIT_STEPS=500
W='<data>\downloads\act-insertion\hub\human_33259aa'; C='<data>\downloads\act-insertion\load_human_33259aa\config_notype.json'
$PY -I repro/eval_insertion.py "$W" "$C" $R/human500 1000 1125 a     # likewise 1125 1250 b, 1250 1375 c, 1375 1500 d
$PY -I repro/classify_insertion.py data/policy/human500 $R/human500_{a,b,c,d}.npz
$PY -I repro/extra_policy_stats.py data/policy/human500_summary.json data/policy/alternative_rules.json $R/human500_{a,b,c,d}.npz
$PY -I repro/report_numbers.py data/policy
# geometry and F1
$PY -I repro/geometry_probe.py data/geometry/geometry_probe.json
$PY -I repro/scripted_on_table.py data/scripted/on_table_z032.csv 2000 2020 0.032
$PY -I repro/classify_insertion.py data/scripted/on_table data/scripted/on_table_z032.npz
# demonstrations
B=<data>/downloads/act-insertion/dataset_cc571a3
ffmpeg -threads 2 -i $B/videos/observation.images.top/chunk-000/file-000.mp4 -vf "select='not(mod(n\,500))'" -fps_mode passthrough -start_number 0 $B/frames0/ep_%03d.png
ffmpeg -threads 2 -i $B/videos/observation.images.top/chunk-000/file-000.mp4 -vf "select='eq(mod(n\,500)\,499)'" -fps_mode passthrough -start_number 0 $B/frames_last/ep_%03d.png
$PY -I repro/replay_demos.py $B $B/frames0 data/demos/demos 0-49
$PY -I repro/classify_insertion.py data/demos/demos data/demos/demos.npz
$PY -I repro/replay_fidelity.py $B data/demos/demos.npz data/demos/demos_summary.json data/demos/replay_fidelity.json
$PY -I repro/replay_vs_video.py data/demos/demos.npz $B/frames_last data/demos/demos_summary.json data/demos/replay_vs_video.json
# figures
$PY -I repro/render_frames.py data/policy/human500_summary.json figures/fig2_policy_drop_after_credit_seed1158.png "atypical (drop):1158:393,418,500" -- $R/human500_{a,b}.npz
$PY -I repro/plot_strips.py data/policy/human500_summary.json data/policy/human500_steps.csv.gz figures/fig4_policy_strips_104_credited.png "title"
```

The checkpoint loader folder `load_human_33259aa/` holds the repo's `config.json` with `pretrained_backbone_weights` set to null, and the same without the `type` key (`config_notype.json`). The weights are read from `hub/human_33259aa/`.
