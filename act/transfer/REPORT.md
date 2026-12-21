# ACT Transfer Cube: audit of "Who has the cube?"

Reviewer: act-transfer (one of nine). Date: 18 December 2026.
Scope: `robot-study/article.md` lines 127-147, `robot-study/methods.md` lines 24 and 39, `STUDY.md` line 33, and the code and data in `transfer-study/`, `transfer-review/`, `handoff-film/`, `aloha/`, `control-check/`, `robot-study/recount.py`, `robot-study/media/06-cube.mp4` and `tmp/actual7/render.py` / `tmp/edition/make.py`.
Everything I wrote is under `audit/act-transfer/`. The new environment is `<data>\envs\act-lerobot`. Downloads are under `<data>\downloads\act-transfer-*`.

## 1. Verdict

**The numbers are right. The framing is overstated, and the new experiment cuts against the section's implied message.**

- **Numbers.** Every count in "Who has the cube?" that I could recompute holds:
  - 160/160 credited for both fits.
  - The altered fit credits 64–72 controls earlier (median 68 = 1.36 s).
  - Sustained handoffs are 160 vs 0, and the donor holds the cube under withdrawal 160/160.
  - 132 rows matched exactly, and 31 one-finger endings.
  - I also re-executed 104 study rows in a separate venv, and every field matched bit for bit.
- **Rewards.** ACT's reward (`sim_env.py:143-167`) gives 4 for any contact between the cube and `vx300s_left/10_left_gripper_finger` with no cube–table contact. ACT takes the maximum over 400 steps. gym-aloha and LeRobot stop at the first 4. Both therefore credit a single control sample.
- **Colours.** Gold = right arm = donor and blue = left arm = receiver, consistently across article, video and code.
- **Interpretation.**
  - The "altered controller" is an open-loop, 10-coefficient interpolation of hand-edited command tapes.
  - Its headline outcomes (no handoff, earlier credit, the donor keeping the cube) are guaranteed by the edits, including a full command freeze after step 240 that the article does not mention.
  - The force data the article cites come from the withdrawal branch only. In the scored altered runs, the receiver's finger bore more than the cube's weight in 130/160 trials, and the receiver alone kept the cube aloft in 110/160 when the donor let go.
- **New experiment.** I ran the published LeRobot ACT checkpoint at the article's cited commit (150 episodes) and the original-ACT-repo checkpoint (50) for the full 400 steps.
  - Official success was 84.0% and 68.0%, matching the model card.
  - 97.6% and 97.1% of credited successes were real handoffs: the receiver alone held the cube at the end.
  - Drops after credit were 2.4% and 2.9%. The donor kept the cube in 0.
  - Credit was early in nearly every success (donor still touching), by a median of 0.4 s.
- **Bottom line.** For the published network, the reward's leniency costs about 2 points of success rate. "A cube that never changed hands" describes the authors' construction, not ACT.

## 2. Findings ranked by severity

No critical findings. Every number in the cube section that I recomputed holds. The problems are in what the numbers are said to show.

### Major

**M1. The altered controller's headline outcomes are built into its training labels, and the article omits the label edit that guarantees them.**

- Claims:
  - article.md:133: "For the other, we deliberately kept the giving hand closed and tilted the receiving wrist in the training examples."
  - article.md:141: "The altered controller got there first every time, by a median of 1.36 seconds."
  - article.md:143: "The original controller completed 160 handoffs. The altered one completed zero."
  - article.md:145: "When we pulled blue away, gold kept the cube airborne all 160 times."
- What I found: the labels make four edits, not two. `transfer-study/fit.py:49-52`:
  ```python
  f[:,220:,13] = 0                                                   # donor grip closed from index 220 to 399
  f[:,:,4] += np.interp(np.arange(400), [180,220,295,320], [0,.14,.14,0])  # receiver wrist +0.14 rad from 180
  f[:,:,[6,13]] = np.clip(f[:,:,[6,13]], .07, .95)
  f[:,240:] = f[:,239:240]                                           # commands 240..399 all = command 239
  ```
  The last line freezes both arms and both grippers for the final 3.2 s.
  - At index 239 the receiver gripper command is 1.0 (fully open) in all 50 demos, clipped to 0.95. The scripted receiver only closes between t = 260 and 310 (`act-source/scripted_policy.py:88-89`).
  - The fitted altered controller predicts receiver 0.95 and donor 0.07 from index 240 on, for all 160 layouts. No command changes at all after index 239 (max change 0.0, checked from `fit.npz`).
- What follows from the edits:
  - **Zero handoffs is guaranteed.** The receiver gripper never closes, and the second receiver finger touched the cube on 0 of 64,000 altered control samples (`trials.csv` n_left_second = 0 on 160/160).
  - **"First every time" is a label schedule.** The tilt is complete at index 220, while the unaltered receiver closes at 260–310. First credit is at 220–226 for every altered layout and 290–292 for every original one. The 64–72-step gap is the gap between two hand-written schedules.
  - **Donor retention under withdrawal is guaranteed.** The donor is commanded closed through step 400.
- The article and methods.md:39 never mention the freeze or the held-open receiver. Only transfer-study/README.md:40 does.
- What the experiment adds beyond reading `get_reward` (`sim_env.py:143-167`) is modest:
  - A one-finger touch on a donor-held cube is physically stable in ACT's MuJoCo 2.3.7 scene: 27,697 of 64,000 altered samples score 4, and 159/160 end at 4.
  - It survives 3 px perception shifts.
  - A 10-coefficient interpolator reproduces it at new layouts.
  - It says nothing about what trained policies do.
- Fix:
  - Describe all four edits in the article.
  - Say that 0 handoffs, earlier credit and donor retention are consequences of those edits.
  - Frame the altered fit as a constructed existence proof of what the reward accepts, not as a behaviour that was observed.

**M2. The force evidence is reported from one branch only. In the runs that were actually scored, the receiver's single finger carried the cube in most trials.**

- Claims:
  - article.md:17: "a cube that never changed hands".
  - article.md:145: "We measured the forces. Gold alone was supporting its weight."
  - article.md:137 caption: "gold retains the cube".
- What I found (`transfer-study/trials.csv`, means over the last 500 solves, upward positive):
  - **frozen_fit** (the scored altered run, no intervention):
    - The donor's mean vertical force is **negative** (pressing down) in 130/160.
    - The receiver (left arm; its second finger never touched) supplies **more than the full 0.4905 N weight** in 130/160 and more than half in 136/160 (max 1.656 N).
    - The donor supplies more than half the weight in only 24/160.
  - **open_donor** (donor opens at 300–320, receiver unchanged):
    - 110/160 end at reward 4 with only L1 touching, no table contact and the cube centre at 235–246 mm.
    - Left-arm support is 0.4917–0.4981 N. Right arm and everything else supply 0 N.
    - 73/160 stay at 4 for all of the last 50 samples.
  - **pull_receiver:** the donor alone holds the cube, as the article says.
- By the article's own force criterion, blue bore the weight in 81% of the scored altered runs, and either hand alone could keep the cube aloft (gold 160/160, blue 110/160). "Never changed hands" is only true under the strict two-receiver-finger definition. The project's own review warned about this (transfer-review/README.md:22: "Claims of continuous donor support in the original frozen run would be misleading.").
- Fix:
  - Report all three branches.
  - Replace "never changed hands" with "was never grasped by both receiving fingers".
  - Say that gold pressed down onto blue's finger in 130/160 of the scored altered runs.

**M3. The published ACT network almost always completes the handoff it is credited for. The article's framing implies a much larger gap.**

- Claims:
  - article.md:17 lists "a cube that never changed hands" beside the basketball result, where the benchmark's own expert data produced the shortcut.
  - article.md:135: "We didn't run the published ACT network."
  - methods.md:18: "A top score can coexist with an incomplete transfer".
- What I found (section 4): I ran the model card's cited checkpoint, and LeRobot's original-ACT-repo checkpoint, for the full 400 steps with no termination.
  - **Human checkpoint.** 123 of 126 credited successes were real handoffs: the receiver alone held the cube clear of the table at step 400 (122 of them for at least the final 0.5 s). The donor kept the cube in 0. The cube fell to the table after credit in 3 (2.4%, 95% CI 0.8–6.8%).
  - **Original-ACT-repo checkpoint.** 33/34 were real handoffs and 1 was a drop.
  - **What does show up is early credit.** The donor was still touching the cube at the first reward-4 sample in 125/126 and 32/34 successes. Credit came a median 19 steps (0.38 s) before the donor first broke contact, IQR 13–26, max 59. Only one receiver finger touched at first credit in 48/126.
  - **So the official rate barely overstates real handoffs:** 84.0% official vs 82.0% receiver-holds-at-end on 150 seeds.
- The article's mechanism is real. In 3 of the 160 credited successes across both checkpoints (126 + 34), the receiver scored by resting one finger on a cube the donor still gripped, and the cube fell when the donor let go. But it is rare, and the donor never kept the cube. For published policies the cost is about 2 points of success rate, not "a cube that never changed hands".
- The article's own strict metric rejects 16 of the human network's 123 real handoffs (13%). All 16 had the required donor-only lift.
  - 15 of them were then held by the receiver alone for 47–82 consecutive samples, but both receiver fingers were never in contact for 25 samples in a row (longest run 13–24). One finger flickers in and out of contact at 50 Hz.
  - The 16th (1054) was receiver-alone only for the final 10 samples.

  This supports the article's own caution (article.md:147) better than the 31 fingertip endings do.
- Fix:
  - Add these measurements to the "Who has the cube?" section.
  - State that the constructed controller shows what the reward accepts, while the published network shows that this rarely changes the score.
  - Drop the cube from the list of headline findings at article.md:17, or qualify it.

### Minor

**m1. The "controllers" are open-loop interpolators, and the article never says "open-loop".**

- Claim: article.md:133: "We built two simple controllers … Each used one overhead image to locate the cube and predict 400 commands."
- What I found. Each controller does four things:
  - It takes the centroid of pixels with R > 130, G < 90 and B < 90 in the first top-camera frame (`fit.py:37-41`).
  - It maps the centroid through 10 cubic monomials (`fit.py:55-57`).
  - It produces all 5,600 numbers by ordinary least squares on 50 examples (`fit.py:59-74`).
  - It replays them without ever looking again (`study.py:19-22,69-72`).
- In effect, each is a smooth interpolation of 50 recorded command sequences. The article's agentive phrasing ("which hand can keep it?", "got there first", "gold kept the cube") attributes choices to a fixed command tape. transfer-study/README.md:3 calls them "RGB policies".
- Fix: add "open-loop" and "they never observe the scene after the first frame" to article.md:133, and drop "policies" from the README.

**m2. The one-finger transport caution misdescribes its experiment and overstates stability.**

- Claims:
  - article.md:147: "When we opened gold and turned blue … the cube sometimes travelled seven centimetres and ended up balanced on one finger. A two-finger rule can miss useful transport."
  - methods.md:39: "31 one-finger transport endings".
- What I found:
  - **The 31 come from a different condition from the one the article describes.** They are from `clear_turn`, which opens gold **and retracts it** (shoulder/elbow ∓0.23 rad over 321–349, `transfer-review/clearance.py:36-37`) before turning blue.
  - **Plain open + turn did much worse.** `turn_open` ended at 4 in only 10/48, with 38–43 mm of travel, not 7 cm.
  - **The cube was not balanced.** Only 2 of the 31 kept reward 4 at all of the last 50 control samples. The other 29 dropped below 4 on 1–6 of them (tail4 = 44–49). At 500 Hz the cube touched nothing on 22–43 of the last 500 solves, so it was bouncing on a fingertip (`transfer-review/frames/fresh_0_clear_turn_400.png`).
- Fix: rewrite as "after we opened gold and moved it away, turning blue carried 31 of 48 cubes 7 cm on one fingertip, with intermittent loss of contact". Drop "useful".

**m3. Training-start reconstruction error is about 4.5 mm. Fine for the study, but it makes sub-5 mm "nearest start" figures meaningless.**

- Claims:
  - methods.md:39: "Training poses were estimated from the donor grasp."
  - transfer-study/README.md:22: "Median distance to the nearest estimated training start was 13.89 mm (minimum 0.30 mm)."
- What I did:
  - Decoded frame 0 of all 50 episodes from the dataset's own top-camera video (`lerobot/aloha_sim_transfer_cube_scripted@c5467ba`, `videos/observation.images.top/chunk-000/file-000.mp4`, AV1, 400 frames per episode).
  - Took the red-pixel centroid with the study's threshold. Counts were 279–393 px.
  - Mapped it to table xy with an affine map fitted to the study's own renders in `fit.npz` (fit residual ≤ 1.2 mm, about 2.5 mm per px).
- Result: FK estimate minus image-implied start is median **4.53 mm**, 90th percentile 6.27 mm, max **9.45 mm**, with mean offset (−1.8, +0.9) mm. 14/50 exceed 5 mm (`scripts/recon_check.py` → `recon_check.csv`).
- The reconstruction is good enough to train the fits; both still reach 160/160. Historical overlap below about 5 mm, including "minimum 0.30 mm", is unresolvable, as transfer-study/README.md:46 half-concedes.
- Fix: report the measured error. Use the dataset's first frames for training images instead of FK estimates.

**m4. Citation details.**

- transfer-review/README.md:54 links the model card as `README.md#L197`, but that file has 66 lines at 9e93545. The early-credit sentence is line 66.
- The model card's note says success registers "as soon as the second arm's gripper makes **antipodal** contact". The reward needs only one finger (L1), so the article's paraphrase "early-credit observation" is fair, but "antipodal" is not what the code requires. Section 4 shows that at first credit the published policy had both receiver fingers on the cube in 78/126 successes and only one in 48/126. "Antipodal" is right most of the time but not always.
- The article's reward link `sim_env.py#L143-L168` runs one line past the function, which ends at 167. Trivial.

**m5. The video caption's "pull the blue hand away on the right" is ambiguous.** In the scene, gold is the right arm. "On the right" means the right-hand panel. Suggest "in the right-hand panel".

## 3. Verified claims

Each item was recomputed from raw rows or code, not READMEs. Recount scripts are in `audit/act-transfer/scripts/`.

| Claim (file:line) | Status | Evidence |
|---|---|---|
| Both fitted controllers reach 4 on 160/160 fresh starts (article.md:141, methods.md:24) | **Correct** | `transfer-study/trials.csv`: peak = 4 for 160/160 original_fit and 160/160 frozen_fit (`scripts/check_trials.py`). I re-ran `study.paired()` for layouts 0–11 and 150 in my own venv (MuJoCo 2.3.7, dm-control 1.0.14, NumPy 1.26.4). Only two path constants were changed (`repro/fit.py:11`, `repro/study.py:9`). All 104 rows, all 8 conditions and every field, including forces, matched the saved CSV bit for bit (`repro/repro_log.txt`). |
| Altered fit reaches 4 first every time; median 1.36 s = 68 controls; range 64–72 (article.md:141, methods.md:39) | **Correct numerically** (see M1 for why it is by construction) | first4: original 290–292 and frozen 220–226 on all 160. Difference min/median/max 64/68/72, all > 0. `robot-study/recount.py:48-53` computes the same thing. DT = 0.02 s (`act-source/constants.py:36`). |
| Sustained-handoff definition and 160 vs 0 (article.md:143, methods.md:39) | **Correct; code matches text** | `transfer-study/study.py:87-91`: `pickup = high & r1 & r2 & ~left & ~surface`, `solo = high & l1 & l2 & ~right & ~surface & maximum.accumulate(pickup)`, transfer = longest run ≥ 25, high = z > 0.10 m. Result: transfer 160 for original, 0 for frozen. |
| Receiver withdrawal: donor keeps cube airborne 160/160, verified by forces (article.md:145) | **Correct for the withdrawal branch** (see M2 for the scored branch) | pull_receiver: both donor fingers on the cube at step 400 in 160/160, no table contact, centre 228.6–239.1 mm. Donor vertical force per solve 0.4866–0.4927 N against a weight of 0.4905 N over the last 500 solves. Left arm and other contacts exactly 0 N. Final score 2 in 160/160. The free joint's 0.01 N frictionloss (`assets/bimanual_viperx_transfer_cube.xml:9`) accounts for the residual. |
| "The review matched 132 shared runs and tested 48 new layouts" (methods.md:24) | **Correct** | My independent reader (`scripts/check_review.py`) found 132 study-group rows in `transfer-review/review_trials.csv` (33 layouts × 4 cases) matching `trials.csv` on all 20 shared fields with 0 mismatches. There are 48 fresh layouts per case, from RandomState 12182026 (`transfer-review/replay.py:125`). On the fresh set, original 48/48 peak, end and transfer; frozen 48 peak, 47 end, 0 transfer. |
| 31 one-finger transport endings (methods.md:39) | **Count correct; description overstated** (m2) | `clearance_trials.csv` clear_turn: 31/48 end at 4 with only `vx300s_left/10_left_gripper_finger` touching. dy 70.21–71.07 mm. 0 non-L1 and 0 right-arm samples in the last second. |
| Reward 4 = cube touches `vx300s_left/10_left_gripper_finger` and not the table (article.md:141) | **Correct** | ACT 742c753 `sim_env.py:143-167`. The local clone is at 742c753 with a clean status (`git rev-parse HEAD`). It checks the ordered pair `("red_box","vx300s_left/10_left_gripper_finger")` and the absence of `("red_box","table")`. The order is reliable because red_box is a box (type 6) and both the finger and table are meshes (type 7) (`assets/scene.xml:22`, `vx300s_left.xml:45`). gym-aloha 0.1.1 `tasks/sim.py:125-149` is identical apart from quote style. Its XML assets equal ACT's apart from whitespace. Stages 1–3 are not required for 4. |
| How ACT turns rewards into success | **Max over a full 400-step episode, no early stop** | `imitate_episodes.py:160,196,227` run `episode_len` = 400 steps (`constants.py:9`). Lines 285–295: `episode_highest_reward = np.max(rewards)`, success = highest == `env_max_reward` (4). One control sample at 4 is enough. |
| How gym-aloha / LeRobot do it | **Terminate at the first 4; success = any step** | gym-aloha 0.1.1 `env.py:180` `terminated = is_success = reward == 4`. Registration default `max_episode_steps=300` (`__init__.py:16`) is overridden by LeRobot 0.3.3 `envs/configs.py:49,78` (`episode_length` 400). LeRobot `scripts/eval.py:140,182` steps until done, and `:314-320` counts success = any `is_success` up to the first done. Same success set as ACT's max. Nothing after first credit is ever observed. |
| Colour and arm naming | **Consistent** | Renderer `tmp/actual7/render.py:89-97` (copied from `handoff-film/render.py:26-34`) paints `vx300s_left/*` blue and `vx300s_right/*` gold. Overlay counts in `tmp/edition/make.py:11-17` use stock_trace r1+r2 for "Gold fingers" and l1+l2 for "Blue fingers". ACT: right arm = donor (picks up), left arm = receiver. The rewarded finger is on the left (blue) arm. In every frame I extracted (`video_frames/contact_sheet.png`), blue is on the left of each panel and gold on the right. "Pull the blue hand away on the right" (article.md:139) refers to the right-hand panel, which is labelled "B / Pull blue away". The overlay counts at step 400 match trials.csv (A: gold 0 / blue 2. B: gold 2 / blue 1. Pull: gold 2 / blue 0). |
| Video is the real layout-0 replay | **Correct** | `tmp/actual7/render.py:46-66` asserts every step's reward, contacts and cube position against `stock_trace.csv` and the row against `trials.csv`. Second half = frozen_fit vs pull_receiver, identical to step 300 (`:67`). |
| STUDY.md:33 "50 handoffs scored full credit at the final step with both donor fingers still touching" | **Correct** | `control-check/paired.csv` freeze240: peak 4 50/50, final 4 50/50, right_both_end 50/50. The tap variant without the freeze has final 4 in 0/50. |
| "We didn't run the published ACT network" (article.md:135) | **True of the study, now remedied** | See section 4. |

## 4. Published-checkpoint results

**Setup.**
- **Environment.** `<data>\envs\act-lerobot`, a uv venv on CPython 3.11.9 with:
  - lerobot 0.3.3 and gym-aloha 0.1.1
  - MuJoCo 2.3.7, dm-control 1.0.14, gymnasium 0.29.1, NumPy 1.26.4
  - torch 2.7.1+cu126 on the RTX 3080
  - Full freeze in `published/env_versions.txt`.
- **Why these versions.** The model card says LeRobot ≤ 0.3.3 needs the legacy checkpoint format. gym-aloha 0.1.1 is the MuJoCo 2.x release used when the checkpoint was evaluated.
- **Checkpoints.** Both are safetensors only, so no pickles were loaded.
  - `lerobot/act_aloha_sim_transfer_cube_human` at the article's cited commit **9e93545** (`model.safetensors` sha256 42772891…, byte-identical to ba73b27).
  - Branch `original_act_repo` @57b06c9 (sha256 1a52e848…), which the card calls "Theirs": trained with ACT's own `imitate_episodes.py`. Its one tensor whose name LeRobot later changed was renamed by rewriting the safetensors header; tensor bytes are untouched.
- **Loading.** Both load with `strict=True`, so all 242 tensor names and shapes match. For the human checkpoint I also checked that every value equals the file (max abs diff 0).
- **Protocol.**
  - `gym.make('gym_aloha/AlohaTransferCube-v0', obs_type='pixels_agent_pos', max_episode_steps=400)`.
  - Seeds 1000–1149 for human and 1000–1049 for original. These are the same seeds as the published `eval_info.json` files.
  - LeRobot's `preprocess_observation` and `policy.select_action`, with chunk 100 and no temporal ensembling, as in `lerobot/scripts/eval.py`.
  - **All 400 steps, ignoring `terminated`.**
  - Cube contacts (L1, L2, any left-arm geom, R1, R2, any right-arm geom, table) and cube pose logged every control step. Vertical contact loads solved at first credit and over the last 50 steps.
- **Code.** `scripts/eval_ckpt.py`, `scripts/classify.py`.
- **Outputs.** `published/human_*.csv|npz`, `published/original_o1.csv|npz`, `published/*_classified.json|csv`, `published/*_summary.txt`.
- **Two workarounds, documented in the code.**
  - LeRobot 0.3.3's `PreTrainedConfig.from_pretrained` re-opens a `NamedTemporaryFile`, which Windows forbids. I parse the same JSON with draccus directly.
  - gym-aloha renders two extra cameras each step and then discards them. I skip those renders. `scripts/check_top_only.py` (output in `published/check_top_only.txt`) shows the effect is no larger than the renderer's own noise:
    - Physics under identical actions is bit-identical with and without the patch.
    - The top image differs by at most 1 intensity level on at most 6 pixels, in 12–14 of 61 frames. Frame 0 is identical.
    - Two *unpatched* renders of the same states differ just as much (11 of 61 frames, max 1 level). This GPU rasterisation noise is why gym-aloha registers the env as `nondeterministic=True`.
    - Seed 1000 reproduced bit for bit across the unpatched smoke run and the patched run.

| | **Human checkpoint @9e93545** (150 episodes) | **Original-ACT-repo checkpoint @57b06c9** (50 episodes) |
|---|---|---|
| **Official protocol success** (reward 4 at any step ≤ 400 = gym-aloha/LeRobot terminate-on-4 = ACT max) | **126/150 = 84.0%** [77.3, 89.0] | **34/50 = 68.0%** [54.2, 79.2] |
| Published `eval_info.json`, same seeds | 126/150 (per-seed agreement 146/150) | 33/50 (per-seed agreement 47/50) |
| Model card, 500 episodes | 83.0% | 68.0% ("Theirs"; eval_info 68.2%) |
| **Sustained handoff**: receiver alone (left-arm contact, no right-arm contact) holds cube clear of the table (no table contact, centre > 5 cm; all also > 10 cm) at step 400, or for ≥ 0.5 s | **123/126** = 97.6% [93.2, 99.2] of successes (82.0% of episodes) | **33/34** = 97.1% [85.1, 99.5] (66.0% of episodes) |
| …of which receiver-alone ≥ 0.5 s ending at step 400 | 122 (≥ 1 s: 111) | 33 (≥ 1 s: 29) |
| …of which both receiver fingers at step 400 | 119 | 33 |
| …of which pass the article's strict ordered metric (donor-only lift, then 25 consecutive bilateral receiver samples, z > 10 cm) | 107 (16 real handoffs rejected) | 30 (3 rejected) |
| **Transient touch, donor still holds cube at step 400** | **0** | **0** |
| **Drop**: reward 4 reached, cube on table at step 400 | **3/126** = 2.4% [0.8, 6.8] (seeds 1011, 1065, 1134) | **1/34** = 2.9% [0.5, 14.9] (seed 1009) |
| Early credit: donor touching cube at first reward-4 sample | 125/126 | 32/34 |
| Steps from first 4 to the donor's first sample without cube contact, median (IQR; max) | 19 (13–26; 59) = 0.38 s | 22 (15–36; 58) = 0.44 s |
| Receiver fingers at first credit (1 / 2) | 48 / 78 | 19 / 15 |
| Donor carries ≥ half the cube's weight at first credit | 84/126 | 16/34 |
| Final-step reward = 4 among successes | 120. Three real handoffs (1017, 1047, 1052) end with only L2 touching, so their final reward is 0. | 33 |
| Failures, max reward 0 / 1 / 2 / 3 | 1 / 12 / 11 / 0 | 1 / 9 / 6 / 0 |

How to read the table:
- **Both protocols credit early.** ACT's peak-over-400 and LeRobot's terminate-on-first-4 give the same success set. In almost every success, that first credit arrives while the donor still holds the cube.
- **The policy then finishes the job.** Credit-without-handoff (drops) is 2–3% of successes. Credit-with-donor-retention never happened.
- **The drops are the article's mechanism, arising naturally but rarely.** Three of the four (human 1065 and 1134, original 1009) follow one pattern:
  - The receiver's rewarded finger L1 rested on a cube the donor still gripped.
  - This produced 23–103 reward-4 samples, of which 0–7 had no donor contact.
  - L2 never touched.
  - When the donor opened (last contact at steps 337–361), the cube fell to the table 11–13 steps later.

  The fourth, human 1011, is different: both receiver fingers touched while the donor held, the receiver held alone for a single sample, the donor last touched at 371, and the cube hit the table at 385.

  All four count as successes in both official protocols.
- **Per-seed outcomes are not bit-stable across runs.** In two runs of the same seeds, first credit moved by one step for 1001 and 1002, and a few seeds flipped relative to the published eval_info. The rates are stable.

## 5. What I couldn't check

- **`lerobot/act_aloha_sim_transfer_cube_scripted` does not exist.**
  - The Hub API returns 401 / not found for that repo.
  - A search for `act_aloha_sim_transfer_cube` lists only the human checkpoint plus third-party copies.
  - In its place I ran the **original_act_repo** branch of the human repo (@57b06c9). That network was trained with ACT's own `imitate_episodes.py` and converted by LeRobot. It is the closest public artefact to "the published ACT network". The ACT authors released no simulation weights that I could find.
- **The current LeRobot stack is untested.** That stack is lerobot ≥ 0.4, gym-aloha ≥ 0.1.2 and MuJoCo 3.x, with the migrated main@27aff44 weights, and it needs Python ≥ 3.12 for lerobot 0.7.1.
  - My runs use the stack the cited checkpoint was evaluated in: LeRobot 0.3.3, gym-aloha 0.1.1 and MuJoCo 2.3.7.
  - Contact behaviour can change between MuJoCo 2.3.7 and 3.x.
- **Only part of the official 500-episode protocol was run.** I ran 150 of its 500 episodes for the human checkpoint and 50 for the original-repo one, within the time box.
- **Per-seed outcomes are not bit-reproducible.**
  - Seed 1000 repeated exactly between two runs.
  - Seed 1001 moved first credit by one step (230 vs 229). Later contact counts differed for 1001 and 1002 (n4 161 vs 155 and 117 vs 111), though their categories did not.
  - The cause is ±1-level rendering noise on a few pixels, which is present even between identical unpatched renders (`published/check_top_only.txt`), possibly plus cuDNN numerics, which I did not force deterministic.
  - Category rates, not individual seeds, are the robust quantity. Per-seed agreement with the published eval_info was 146/150 and 47/50.
- **I did not re-run the whole 1,280-trial study or the review.** I re-ran 104 study rows (13 layouts × 8 conditions) bit-exactly. The rest I recounted from the saved CSVs.
- **I did not regenerate the 06-cube.mp4 frames.** I checked the renderer and overlay code and the extracted frames against the CSVs.
- **The altered labels were never trained into a closed-loop network,** so whether ACT trained on them would generalise the touch-only behaviour is unknown.
- **No hardware.**

## 6. Recommended experiments

1. **Put the published-checkpoint result in the article,** next to or instead of the constructed counterexample. Report official success, receiver-alone at step 400, early credit (donor still touching at first 4) and post-credit drops as separate numbers.
2. **Complete the official protocol.**
   - Run all 500 seeds (1000–1499) for both checkpoints.
   - Repeat in the current LeRobot / gym-aloha / MuJoCo 3 stack with main@27aff44.
   - Run each seed twice to bound GPU nondeterminism. Report Wilson intervals per category.
3. **Train a closed-loop ACT on the altered labels.** If the claim is about "learned controllers", train LeRobot ACT on the scripted demos with the four label edits made explicit (or without the freeze), then measure first credit, final credit and handoffs. That would test whether a real image-and-state policy reproduces the touch-only state, rather than a 10-coefficient replay.
4. **Separate the edits.** Train fits on each edit alone: wrist tilt only, donor closed only, freeze only. `control-check/paired.csv` already shows that pitch-only gives peak 4 on 50/50 but final 4 on 0/50 for replays. That would show which edit produces which headline number.
5. **Use load-based possession for "who has the cube".** Report the per-arm vertical support share in the unperturbed scored runs, alongside the strict bilateral metric, for every condition and for the published policy.
6. **Test the one-finger transport properly.** Hold for at least 2 s after the turn, add a small perturbation, and count control samples with no contact before calling it transport.
7. **Use the dataset's first frames for training starts** (this audit's `recon_check.py`) instead of FK at action 140. Then rerun the nearest-start analysis.

## Appendix: reproduce this audit

From the project root, in Git Bash.
- `$ROOTPY` = `.venv/Scripts/python.exe`. It is used read-only, for CSV and NPZ recounts.
- `$AUD` = `<data>\envs\act-lerobot\Scripts\python.exe`.

```bash
# Part 1 recounts (read-only)
$ROOTPY -B -I audit/act-transfer/scripts/check_trials.py transfer-study/trials.csv
$ROOTPY -B -I audit/act-transfer/scripts/check_review.py .
# reconstruction check: dataset video from lerobot/aloha_sim_transfer_cube_scripted@c5467ba (parquet sha256 4c74dc47… matches the project's)
ffmpeg -threads 2 -i <data>/downloads/act-transfer-dataset/videos/observation.images.top/chunk-000/file-000.mp4 \
       -vf "select='not(mod(n\,400))'" -fps_mode passthrough <data>/downloads/act-transfer-dataset/frames0/ep_%02d.png
$ROOTPY -B -I audit/act-transfer/scripts/recon_check.py transfer-study/fit.npz <data>/downloads/act-transfer-dataset/frames0 audit/act-transfer/recon_check.csv
# bit-exact re-execution of 13 study layouts × 8 conditions (copies differ from the originals only in two path constants)
cd audit/act-transfer/repro && $AUD -B run_subset.py 0 1 2 3 4 5 6 7 8 9 10 11 150

# Part 2 (published checkpoints). Checkpoint folders and their provenance: <data>\downloads\act-transfer-ckpt\README.txt
cd audit/act-transfer/published
export TORCH_HOME='<data>\downloads\act-transfer-torchhub' OMP_NUM_THREADS=1 AUDIT_TOP_ONLY=1
$AUD -I ../scripts/eval_ckpt.py '<data>\downloads\act-transfer-ckpt\load_human_9e93545' human 1000 1050 h1   # likewise 1050-1100 h2, 1100-1150 h3
$AUD -I ../scripts/eval_ckpt.py '<data>\downloads\act-transfer-ckpt\load_original_57b06c9' original 1000 1050 o1
$ROOTPY -B -I ../scripts/classify.py human_9e93545 <data>/downloads/act-transfer-ckpt/human_9e93545/eval_info.json human_classified.json human_h1.npz human_h2.npz human_h3.npz
$ROOTPY -B -I ../scripts/classify.py original_act_repo_57b06c9 <data>/downloads/act-transfer-ckpt/original_act_repo_57b06c9/eval_info.json original_classified.json original_o1.npz
$AUD -I ../scripts/check_top_only.py
```

Expect about 7 minutes of startup per process on this machine; most of it is importing lerobot and torch from the hard disk. Episodes then take 20–35 s each with four processes sharing the GPU.

Files in this folder:
- `scripts/`: every script I wrote.
- `repro/`: path-patched copies of `fit.py` and `study.py`, plus `repro_trials.csv` and `repro_log.txt`.
- `published/`: per-episode CSV and NPZ traces, classified JSON/CSV, summaries, `env_versions.txt` and `check_top_only.txt`.
- `recon_check.csv`.
- `video_frames/`: 1 fps frames from `06-cube.mp4` and `contact_sheet.png`.
- `external/`: the model card README at 9e93545 and 27aff44.
- `env_install.log`.
