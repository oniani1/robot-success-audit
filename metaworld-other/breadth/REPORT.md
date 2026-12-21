# Audit: Meta-World beyond Basketball

Scope: Stick Push and Hammer (article section "The tool arrives 91 steps late", methods table), the 50-task replay ("How much could a recording do?"), and Door Open (methods table, notebook). I regenerated all evidence from the original files with my own scripts in `audit/metaworld-breadth/scripts/`; their outputs are in `audit/metaworld-breadth/out/`. Interpreter: the project `.venv` (Python 3.11.9, metaworld 3.1.2, MuJoCo 3.3.0, Gymnasium 1.4.0, NumPy 2.4.6). No project file was modified. All runs used at most 4 worker processes.

## 1. Verdict

**Every Meta-World number in my scope reproduces exactly. No finding is critical. The replay section's interpretation is overstated in five major ways that a reader can't detect from the article.**

What holds:
- The counts are right: 4,935 and 1,868 out of 5,000, Basketball 0/100, six tasks at 100/100, 942/1,000 in the follow-up, and the plate steps 54–57.
- The saved records are deterministic. 480 fresh re-runs and 12 re-recorded tapes match bit-for-bit.
- The replay really is open-loop.
- Stick Push, Hammer and Door Open hold as stated. The Stick Push timing barely depends on how "contact" is defined: 129 or 130 for the featured run.

What is overstated:
1. **Three of the six 100/100 tasks have no layout variation at all, and the benchmark's own expert is itself a recording there.** In Plate Slide Side, Plate Slide Back and Plate Slide Back Side, all 100 "fresh layouts" are one physical scene. The scripted expert never reads the goal, so it plays one bit-identical 500-command sequence in every layout. Replay and live are the same motion. That accounts for 300 of the 1,868 replay passes and 300 of the 1,000 follow-up attempts. Even the live expert scores 0/100 on these tasks at step 500.
2. **The perfect scores have precise, mundane causes, and the article states none of them.**
   - Plate Slide Side: the whole goal box fits inside the 7 cm success sphere.
   - The other two plate tasks: a sweep through the goal region, which the any-step rule credits.
   - Door Close and Drawer Close: the part is pushed to the end of its travel, and the target is attached to the part.
   - Faucet Open: the lever overruns its soft stop by about 36°, and the any-step rule credits it for passing through the success band on the way.
3. **"100 fresh layouts" overstates the variation.**
   - In 8 tasks the randomization is partial. Four tasks have one physical scene (only the goal coordinate changes). Three have a fixed target. In Stick Push the container never moves and the target varies 5 cm inside a 12 cm radius.
   - Every task reuses the same random draws. The recording therefore sits at the same relative spot in 23 tasks (the far y-edge wherever y varies), so the per-task results are correlated.
4. **The 942/1,000 follow-up is outcome-selected and 30% duplicated.** The article presents it without that caveat. The pooled 1,868 has no valid uncertainty attached: a task-clustered 95% interval is 27.7–47.8%, against 36.0–38.7% if the attempts are naively treated as independent.
5. **The methods call replay "a diagnostic of feedback demand".** The study's own open-loop shortcuts contradict this. Hammer replay scores 8/100, yet a fixed 37-step sequence scores 100/100.

Recommendation: keep the numbers. Rewrite about six sentences (fixes below) and publish the per-task mechanism table (§4).

## 2. Findings ranked by severity

### Critical

None. No published number or factual sentence in my scope is false. The closest call is M1. It changes what the replay results mean, but not whether they are true.

### Major

#### M1. In the three goal-blind plate tasks the "live expert" is itself a fixed recording on a fixed scene

**Claim.** `robot-study/article.md:113` says "Then we played each sequence on 100 fresh layouts without letting the robot see the scene. We also ran the live expert on those same layouts." `:117` says "Six other tasks went 100 for 100 … Three plate tasks produced identical commands across recording seeds, so we took a closer look at one of them." `:119-123` is the plate film and the "single plate position … every sampled goal" paragraph.

**Found.**
- **The puck start never changes.** `obj_low == obj_high` in `metaworld/envs/sawyer_plate_slide_side_v3.py:30-31`, `sawyer_plate_slide_back_v3.py:30-31` and `sawyer_plate_slide_back_side_v3.py:45-46`.
- **The goal fixture does not move either.**
  - `side:114` and `back:114` assign `data.body("puck_goal").xpos`, which forward kinematics overwrites.
  - `back_side:136` sets the fixture to the fixed puck start.
  - Only the 3-number goal coordinate changes.
  - A physical-scene hash (qpos, qvel, body/geom poses, excluding the goal) gives **1 unique scene in 100 layouts** for all three tasks, and for Pick Out Of Hole (`out/spans.csv`, column `unique_physical`).
- **The expert discards the goal.** Each policy's `_parse_obs` puts `obs[7:]`, which includes the goal, into `"unused_2"` (`metaworld/policies/sawyer_plate_slide_side_v3_policy.py:25`, `…back_v3_policy.py:20`, `…back_side_v3_policy.py:20`). Shifting the observed goal by 3 cm changes the expert's command on 0 of 500 steps (`out/goal_use.csv`).
- **Consequence 1: the live expert issues exactly one command sequence across all 100 test layouts, bit-identical to the saved tape.** `out/plates_check.csv` shows `distinct_live_action_sequences_100_layouts = 1` and `live_seq_equals_saved_tape = 1` for all three tasks. Live and replay success flags are identical in 100/100 rows (`out/recount.csv`, `rows_identical_flags`). The puck paths differ by at most 7.8 nm, because the tape stores float32 actions as float64.
- **Consequence 2: the passes come from goal geometry and the any-step rule, not from replay surviving new layouts.**
  - *Plate Slide Side.* The goal box is 5 × 12 cm (`side:26-27`) and the puck rides 1.5 cm above the goal plane. Every point of the box lies within √(2.5² + 6² + 1.5²) = **6.67 cm** of its centre, under the **7 cm** radius (`side:78`). A puck passing the box centre therefore satisfies every goal the task can generate, not just the 100 sampled. This happens at steps 54–57; the worst sampled goal is 6.945 cm away.
  - *Plate Slide Back and Back Side.* The goal is a 20 cm segment (`back:26-27`, `back_side:41-42`). The puck sweeps along it: at most 74 and 76 goals qualify at any one step, and none at step 500. The last qualifying step is 98 for Back and 492 for Back Side.
  - All three tasks score **0/100 at step 500 for the live expert as well** (`out/recount.csv`, `live_end`).
- **Consequence 3:** 300 of the 1,868 replay passes and 300 of the 4,935 live passes are three trajectories counted 100 times each. Without these tasks the totals are replay **1,568/4,700** and live **4,635/4,700**.

**Evidence.** `scripts/plates_check.py`, which re-records seeds 8711–8715, runs the live expert on all 100 layouts and projects the replay path onto all goals; `scripts/layouts.py`; `scripts/goal_use.py`.

**Fix.** Replace the plate sentences with something like: "In three plate tasks the puck always starts in the same place and the benchmark's scripted expert ignores the goal. It plays the same 500 commands in every layout, so replay and live are the same motion. They pass because the puck slides through the goal region, which the any-step rule credits. In Plate Slide Side the whole goal range fits inside the 7 cm success radius. At the final step the expert itself scores 0/100." Report the totals with and without these tasks.

#### M2. "100 fresh layouts": randomization often misses what matters, and every task reuses the same random draws

**Claim.** `article.md:113` says "100 fresh layouts"; `article.md:191` says "fresh MT1 layouts". `methods.md:25` says "One nail position, 100 hammer positions" (this caveat is disclosed for Hammer only).

**Found.**
- **How layouts are made.**
  - `reset(seed=…)` is ignored. The docstring at `metaworld/sawyer_xyz_env.py:670` says "Ignored, use `seed()` instead". I verified this on all 50 tasks: seeds 870100, 1 and None produce identical fingerprints.
  - All variation comes from `set_task`, which freezes `_last_rand_vec` (`sawyer_xyz_env.py:308-309, 699-701`). That vector was drawn by `_make_tasks` after `np.random.seed(seed)` (`metaworld/__init__.py:134, 152-153`).
  - All 5,050 layout fingerprints (50 tasks × 101 layouts) reproduce, each task has 100 distinct rand_vecs, and the recording layout is distinct from all of them (`out/layouts.csv`). So the layouts are genuinely new samples.
- **Physically, the variation is often thin.**
  - **One physical scene:** the three plate tasks and Pick Out Of Hole.
  - **Target identical in every layout:** Hammer, Bin Picking and Sweep Into. In Hammer the nail and box "are not randomized" (`envs/sawyer_hammer_v3.py:111`); only the hammer moves.
  - **Stick Push:** the container start is identical in all layouts (`envs/sawyer_stick_push_v3.py:52-54, 161`). The target moves only 4.9 cm (y 0.55–0.60, `:30-31`), inside the 12 cm success radius (`:82`). So the push needs no goal information at all.
- **The draws are shared across tasks.**
  - `np.random.seed(s)` produces the same uniform numbers for every task. Each `reset()` inside `_make_tasks` consumes two vectors, because `reset_model` runs twice.
  - For seed 8711 the first draws are 0.4298, 0.7507, 0.5481, 0.5179, 0.999, 0.4303, so the recording uses draws 4–6.
  - As a result, in 23 tasks the recording sits at the **same relative position of the randomization box: x = 0.518, and y = 0.999 (the far edge) wherever y is randomized** (`out/capture.csv`, `source_position_in_box`).
  - The 100 test layouts are likewise the same 100 relative positions in every task with the same reset-space dimension.
  - The follow-up recordings repeat the pattern. In every task with a 3-D reset space, seed 8715 sits at x = 0.26 of the box; that is the recording that dropped to 14/25 in Faucet Close and 23/25 in Drawer Close.
  - So per-task replay rates are correlated by design, and each depends on one systematically placed recording.

**Fix.**
- Say what varies physically in each task (§4, columns *Randomized*, *Target*, *Scenes*).
- Change "fresh layouts" to "new random goal/object vectors; in four tasks only the goal coordinate changes".
- Use task-specific seeds, for example a base seed plus a task index.
- Record several sources per task at random positions.

#### M3. The "ten strongest" follow-up is outcome-selected and 30% duplicated, yet the article presents it as a check

**Claim.** `article.md:117` says "We checked the ten strongest tasks with four more recordings and 25 new layouts apiece. Replay passed 942 of 1,000 attempts." `methods.md:27` repeats it. The only caveat appears in methods (`methods.md:37`, "use outcomes to select cases"); the article has none.

**Found.**
- **The rule was written after seeing results.** `breadth/followup.md:3` says it was "Added after looking at the first eight completed task rows (through Button Press Wall)", and it selects on the outcome (≥80/100).
- **Re-checked counts.** 942/1,000 (`out/recount.csv`), against 964/1,000 for the same ten tasks in the primary sample. That is the drop expected from regression to the mean.
- **300 attempts are duplicates.** The five recordings of each plate task are identical (my re-recording: `distinct_recordings_8711_8715 = 1`). So 300 attempts are three trajectories, each guaranteed 25/25.
- **The seven informative tasks score 642/700**, against 664/700 in the primary sample.
  - Per-task drops: Handle Press 90→76 and Faucet Close 93→81.
  - Single recordings range from 14 to 24/25 in Faucet Close and from 15 to 23/25 in Handle Press. I reproduced these exactly; all 200 rows match (`out/followup_recount.csv`).
- **The attempts are not independent.** The 1,000 attempts reuse 250 layouts, and four recordings share each 25-layout set.

**Fix.** Present it as an exploratory robustness check of recording choice: "For the seven tasks with distinct recordings, 642/700; single recordings ranged 56–96% in Faucet Close." Drop "checked" or add "selected after seeing the first results". Exclude the identical plate recordings.

#### M4. The pooled replay count is presented without valid uncertainty, and per-task rates rest on one tape

**Claim.** `article.md:115` says "The recordings passed 1,868." `methods.md:27` says "Fixed replay scored 1,868/5,000 …"

**Found.**
- The per-task outcomes are bimodal: 6 tasks at 100/100, 10 at ≥80, 21 at 1–20 and 4 at 0.
- Treating all 5,000 attempts as independent gives a 95% Wilson interval of 36.0–38.7%. A **task-clustered bootstrap gives 27.7–47.8%**, about 7× wider (`scripts/recount.py`).
- **Recording choice adds a further, unquantified component.** It is measured only for the follow-up tasks, where it is large (Faucet Close: 56–96% per recording).
- The breadth README itself says an independent-trial interval is "inappropriate" (`breadth/README.md:16`). The article gives the pooled count with no caveat.

**Fix.**
- Report per-task rates with Wilson intervals (the `replay_ci95` column in `per_task.csv`) and the distribution.
- If a pooled figure is kept, give a task- and recording-clustered interval and say it describes one recording per task.

#### M5. "This is a diagnostic of feedback demand" is contradicted by the study's own open-loop sequences

**Claim.** `methods.md:27`: "Fixed replay … This is a diagnostic of feedback demand."

**Found.**
- **Hammer.** Replaying the expert tape scores **8/100**. The study's own fixed 37-step open-loop sequence (`metaworld-scan/tools_audit.py:14`) scores **100/100**; my re-run reproduces this (`out/stick_hammer.csv`).
- **Stick Push.** Replay scores 65/100, against **100/100** for the fixed 149-step sequence.
- Transfer of one expert recording is therefore a lower bound on what a fixed motion can do. A low replay rate does not show that a task demands feedback.
- `breadth/design.md:9` acknowledges the converse: a high score can have an innocent explanation.

**Fix.** Use "measures how far one expert recording transfers to new layouts (a lower bound on open-loop solvability)". Better still, add the optimized open-loop baseline in §6.

### Minor

#### m1. The Stick Push control is misdescribed

`article.md:105` says "we repeated the push and skipped the trip back for the stick". The control is `stick[:98] + moves((51, 0, 0, 0, -1))` (`metaworld-scan/tools_audit.py:24`), which keeps the 35-step return. Its hand ends at x = −0.050, y = 0.600, z = 0.196 (`metaworld-scan/trace-stick-push-v3-73.csv`, control rows 98–500). That is about 18 cm directly above the stick (x = −0.068). So the control skipped only the descent, grasp and lift. The conclusion is unaffected: I re-ran it with 0/50 passes, 50/50 entries into the success radius, and zero robot–stick contacts in all 50 runs. **Fix:** "skipped picking up the stick".

#### m2. "Reached its target"

`article.md:101` says "the container reached its target at step 38", and `:105` says "reached the target all 50 times". At step 38 the container was **115 mm** from the target point; it had just entered the 120 mm success radius (121.5 mm at step 37; trace rows 37–38). The film caption, "reaches the goal region", is accurate. **Fix:** "came within the 12 cm success radius".

#### m3. The Stick Push "100 out of 100" barely varies what the shortcut needs

`article.md:103` says "Our scripted sequence passed 100 times out of 100." The container start is the same in all 100 starts, and the target moves 4.9 cm inside a 12 cm radius. Only the stick moves (5 × 4 cm). So the 100/100 measures one deterministic push plus a grasp that tolerates the stick's position. (Hammer's equivalent, one nail position, is disclosed in `methods.md:25`; my re-run found zero robot–hammer contacts.) **Fix:** add one sentence saying the container start is fixed and the target moves 5 cm inside a 12 cm radius.

#### m4. The featured Stick Push timing is robust; give the range

Claims: the title "91 steps late", the caption at `article.md:99`, and `:101`. I re-ran all 100 bypass runs with my own contact instrumentation (`scripts/stick_hammer.py`; replay error against the saved trace 4.2e-9).

| First robot–stick "touch" definition | Featured run (seed 73, index 0) | 100 runs |
|---|---:|---|
| Any contact in `data.contact` at any substep (the authors' definition; includes the 1 mm pad margin) | 129 | 117–129, median 125 |
| Penetration only (`dist < 0`) | 129 | 119–130 |
| Any contact after the step | 129 | 117–129 |
| Positive normal force after the step (`mj_contactForce`) | 129 | 117–129 |
| The checker's own `touching_main_object` (both pads, positive force) | 130 | 129–130 |
| Stick moved more than 0.5 mm | 130 | 119–133 |

- Entry into the 12 cm radius happens at steps 37–39. The gap after entry is 79–92 steps (median 88) under the authors' definition, or 90–93 (median 92) under the checker's.
- The featured run ties for the latest first contact (16 of 100 runs touch first at 129).
- **The stick never touches the container in 500 steps in 0/100 runs**, which is stronger than "before success".
- First success is at step 142 in all 100 runs; the flag is lost by steps 159–162.
- **Fix (optional):** "79–93 steps later across the 100 runs".

#### m5. Door Open: "good work" is interpretive, but the benchmark's own reward supports it

`robot-study/notebook.md:9` says "A later check can also reject good work … They'd opened the door further, moving the handle past the accepted range." `methods.md:18` says "discard some doors that opened further". The README caveat "The logs do not decide the desired final angle" (`breadth/README.md:24`) was dropped.

What the source shows:
- **The success flag** tests handle x within 8 cm of the target (`envs/sawyer_door_v3.py:79`). That accepts a hinge angle of **79.4°–104.0°**, from my kinematic sweep (`out/joint_targets.log`).
- **The joint** stops at 114.6°.
- **The dense reward's "opened" term** (`sawyer_door_v3.py:171-173`, `tolerance(π/2 + π/6 − angle, bounds=(0, 0.5))`) gives full credit for **91.4°–120°**. Every credited run ends with reward 10 and flag 0 (`breadth/door.csv`).
- **Data:**
  - 97 credited runs.
  - First credit at 79.2°–80.4° (median 79.76°).
  - The flag is lost at about 104° (103.3°–104.0°).
  - Final angle 105.1°–114.5° (median 109.19°).
  - The flag lasts only 29–44 steps (median 30).

**Fix:** cite the reward band as the evidence for "good work" and state the success band.

#### m6. "Reproduced every one of the 50,000 step-by-step decisions" is near-tautological

`article.md:123`. Because all 100 replays are one motion on one scene (M1), the check verifies determinism and the 7 cm distance formula; it does not test a separate hypothesis. I confirm 0 mismatches in 50,000 cells, all 100 goals qualifying at steps 54–57, none after step 83 and none at step 500. **Fix:** "Because the 100 replays are the same motion, scoring that one path …"

#### m7. No mechanism is given, and the door/drawer intuition does not extend to faucet, handle and button

`article.md:125` says "A fixed motion can be a perfectly good way to close a drawer." Measured during the replays (`out/stops.csv`, `out/joint_targets.log`):
- **Door Close and Drawer Close do end against a real stop.**
  - The door overruns its closed position by at most 1.8°; the drawer rests 4.1 mm past nominal.
  - The success zones are the last 10.0° and the last 3.1 cm of travel.
- **Faucet and handle parts overrun their soft limits by a median 29–36° and 40–51 mm.**
  - Their success is a pass through the zone.
  - Faucet Open replay ends in the zone in only 67/100 runs, Handle Press in 43/100.
- **Button tasks** set their thresholds 3.1–13.1 mm *beyond* the joint stop. They are reachable only by overdriving the soft limit; replay overdrives Button Press Wall by 12–25 mm.
- **Lever Pull's** success pose (q = −π/2 ± π/24) lies outside its declared range [0, 1.57].

**Fix:** add the §4 mechanism lines.

## 3. Verified claims

| Claim (file:line) | Status | Evidence |
|---|---|---|
| Live expert 4,935/5,000; replay 1,868/5,000 (article:115) | ✔ exact | Recounted from the NPZ bit arrays, not the summary (`scripts/recount.py`) |
| Basketball 0/100; six tasks 100/100 (article:117) | ✔ | `out/recount.csv` |
| The ten strongest tasks (≥80) score 942/1,000 on four more recordings × 25 layouts (article:117) | ✔ | `breadth/repeat/*.csv`. For Faucet Close and Handle Press I re-recorded all four tapes and replayed all 25 layouts; 200/200 rows match |
| Three plate tasks give identical commands across recording seeds (article:117) | ✔, and stronger (M1) | Seeds 8711–8715 give 1 distinct tape; the live expert gives 1 sequence across all 100 layouts |
| One plate path qualifies for all 100 goals at steps 54–57 and for none at the end; the projection reproduces all 50,000 decisions (article:119–123) | ✔ | `out/plates_check.csv`: steps 54 55 56 57; last qualifying step 83; 0 mismatches |
| Replay is open-loop with no dependence on observations | ✔ | `breadth/collect.py:28` uses `tape[t]` whenever a tape is given; 500 steps, no early stop. Replay run alone (no preceding live episode) reproduces flags and float32 rewards in 240/240 episodes across 12 tasks; live 240/240; source tapes 12/12 (`out/determinism.csv`) |
| Layouts are new random draws, disjoint from the recording | ✔ (see M2) | 5,050/5,050 fingerprints reproduce; 100 distinct rand_vecs per task |
| Stick Push: 100/100, and the stick never touched the container before success (article:103) | ✔ | 100/100 at step 142; 0/100 stick–container contacts through step 500 |
| Example run: entry at 38, first stick contact at 129, pass at 142 (article:99–101) | ✔ | Values 38, 129 and 142 reproduce; 130 under the checker's own grasp test (m4) |
| 0/50 pass without the pickup while 50/50 reach the radius (article:105) | ✔ (wording: m1) | `out/stick_hammer.csv`, control mode |
| The checker requires grasping and lifting the stick (article:107) | ✔ | `envs/sawyer_stick_push_v3.py:82-91` requires container ≤ 0.12 m, plus `touching_main_object` (both pads, positive force on `objGeom` = the stick box, `assets/objects/assets/stick.xml:4`; `sawyer_xyz_env.py:393-440`), plus stick z − 0.01 above its reset z |
| Hammer 100/100 with zero tool–target contact; one nail position, 100 hammer positions (methods:25) | ✔ | 100/100 at step 37; 0 robot–hammer and 0 hammer–nail contacts; still successful at step 500 in 100/100; nail fixed at `envs/sawyer_hammer_v3.py:111`; success is nail joint > 0.09 m (`:204`, source comment "could be hacked easily") |
| All 97 credited Door Open runs lost the flag by step 500; median opening 80° → 109° (notebook:9, methods:28) | ✔ | `breadth/door.csv`: 97/97 end with flag 0; 79.76° → 109.19° |
| Films 04-stick.mp4 and 05-plate.mp4 match the data | ✔ (10 sampled frames) | Stick film: "in range" at step 38, "first touch at step 129"; plate film: 0 → 70 → 92 → 0/100 in range at steps 1, 48, 59, 126 and 500; uses the 3D-adjusted radius √(0.07² − z²) |

## 4. Per-task table: randomization vs tolerance vs replay rate

**CSV:** `audit/metaworld-breadth/per_task.csv` (50 rows). Columns:
- the success rule, tolerance and source line;
- the randomized spans of the rand_vec;
- object and target spans across the 100 layouts;
- whether the target is attached to the part;
- the physical-scene count;
- expert goal sensitivity;
- whether the nominal joint limit lies inside the success zone;
- the measured replay overrun;
- live and replay counts with Wilson 95% intervals;
- end-of-episode counts;
- grid estimates;
- capture radius;
- the recording's position in the box;
- a mechanism label.

### Mechanism, stated so it can be checked

**A1. Goal range smaller than tolerance (Plate Slide Side).** One scene; a goal-blind expert. Every point of the 5 × 12 cm goal box is within 6.67 cm (3D) of its centre, under the 7 cm radius. One puck position satisfies the whole goal distribution.

**A2. Sweep plus the any-step rule (Plate Slide Back, Back Side).** One scene; a goal-blind expert. The puck traverses a 20 cm goal segment and is credited when it passes each goal. Final-step success is 0/100 for live and replay alike.

**B. End of travel, target attached to the part (Door Close, Drawer Close).**
- *Door Close.* Success means within 10.0° of closed. The door overruns closed by at most 1.8°. The 36 cm open panel faces a ±5 cm base shift.
- *Drawer Close.* Success means within 3.1 cm of closed. The drawer rests 4.1 mm past nominal. The 20 cm drawer front matches the 20 cm x-range, and the recording's drawer sits about 4 mm from the range centre (x = 0.004).
- *Both.* The target moves with the part (target − part span 0.00 cm), so no goal information is needed. A grid over the **entire** randomization box succeeds at 81/81 and 41/41 points, and the part is still in the zone at step 500.

**B2. Pass-through on a soft limit (Faucet Open and Close, Handle Press and Side).** The target is attached to the part.
- The part overruns its nominal limit by a median 36° (Faucet Open), 29° (Faucet Close), 51 mm (Handle Press) and 40 mm (Handle Press Side).
- Success is the any-step credit for passing through the zone: 79°–111° for Faucet Open; 7.7–11.7 cm of travel for Handle Press.
- Grid success: Faucet Open 1.00; Faucet Close 0.94, with misses only at the far x-edge; Handle Press 0.86; Handle Press Side 0.90.
- Step-500 success: 67, 78, 43 and 43 out of 100.

**B3. Threshold beyond the stop (the four button tasks).**
- Success requires overdriving the soft limit by 3.1 mm (Button Press Wall), 13.1 mm (Button Press) or 9.2 mm (both Topdown variants).
- Replay overdrives Button Press Wall by 12–25 mm. Grid success 0.92.

**Replay failure elsewhere follows a capture radius around the recording's layout.** "Succeeds if and only if the layout is within *r* of the recording" classifies the 100 outcomes with high accuracy:

| Task | Capture radius | Accuracy | Base rate |
|---|---:|---:|---:|
| Drawer Open | 7.4 cm | 0.99 | 0.78 |
| Window Close | 10.6 cm | 1.00 | 0.71 |
| Plate Slide (ordinary) | 7.1 cm | 1.00 | 0.66 |
| Door Open | 4.6 cm | 0.95 | 0.65 |
| Button Press Topdown | 5.9 cm | 0.99 | 0.72 |
| Bin Picking | 3.5 cm | 0.98 | 0.85 |
| Pick Out Of Hole | 5.4 cm | 0.96 | 0.87 |

Where it can be measured, grasp- or alignment-dependent tasks have capture radii of only about 2–4 cm (Assembly 2.3, Coffee Pull 2.5, Hammer 2.6, Sweep Into 2.7, Bin Picking 3.5 cm), against 10–30 cm randomization ranges. Basketball, Pick Place and the peg tasks have too few successes to estimate a radius. Grid estimates over the full boxes agree with the 100-sample rates: Faucet Close 0.94 vs 0.93, Button Press Wall 0.92 vs 0.92, Door Open 0.40 vs 0.35, Stick Push 0.63 vs 0.65, Window Close 0.71 vs 0.71, Drawer Open 0.73 vs 0.78.

### All 50 tasks

Column guide:
- *Randomized*: rand_vec spans ≥ 0.5 cm, in cm.
- *Target*: whether the target is attached to the moving part, independent of it, or fixed.
- *Scenes*: distinct physical scenes among the 100 layouts.
- *Nominal limit in zone*: articulated tasks only.
- *Replay overrun*: median excursion past that limit during replay.
- *Grid*: trapezoid-weighted success over a regular grid of the full box.
- *Capture r*: best distance threshold from the recording (accuracy).

| Task | Randomized (cm) | Target span (cm) | Target | Scenes | Success rule (tol.) | Nominal limit in zone | Replay overrun (median) | Live | Replay [95% CI] | Replay at 500 | Grid | Capture r cm (acc) |
|---|---|---:|---|---:|---|---|---|---:|---|---:|---:|---|
| door-close | 9.9 x 9.4 | 12.4 | on part | 100 | \|handle - target\| (3D) (8 cm) | yes | 1.0 deg | 100 | 100 [96.3-100.0] | 100 | 1.0 | >= 10.1 (all hit) |
| drawer-close | 19.9 | 19.9 | on part | 100 | \|handle - target\| (3D) (5.5 cm) | yes | 4.1 mm | 100 | 100 [96.3-100.0] | 100 | 1.0 | >= 10.3 (all hit) |
| faucet-open | 9.9 x 4.7 | 10.4 | on part | 100 | \|handle end - target\| (3D) (7 cm) | yes | 35.6 deg | 100 | 100 [96.3-100.0] | 67 | 1.0 | >= 6.5 (all hit) |
| plate-slide-back-side | 19.9 | 19.9 | independent | 1 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 100 [96.3-100.0] | 0 | 1.0 | >= 18.8 (all hit) |
| plate-slide-back | 19.9 | 19.9 | independent | 1 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 100 [96.3-100.0] | 0 | 1.0 | >= 18.8 (all hit) |
| plate-slide-side | 5.0 x 11.9 | 12.1 | independent | 1 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 100 [96.3-100.0] | 0 | 1.0 | >= 6.8 (all hit) |
| faucet-close | 19.9 x 4.7 | 19.9 | on part | 100 | \|handle end - target\| (3D) (7 cm) | yes | 28.7 deg | 100 | 93 [86.3-96.6] | 78 | 0.938 | - |
| button-press-wall | 9.9 x 4.7 | 10.4 | on part | 100 | \|button_y - target_y\| (3 cm) | no: beyond | 12.3 mm | 95 | 92 [85.0-95.9] | 33 | 0.922 | 5.9 (0.96) |
| handle-press | 19.9 x 9.4 | 20.9 | on part | 100 | \|handle_z - target_z\| (2 cm) | yes | 51.3 mm | 100 | 90 [82.6-94.5] | 43 | 0.859 | - |
| handle-press-side | 9.9 x 9.4 | 12.4 | on part | 100 | \|handle_z - target_z\| (2 cm) | yes | 39.6 mm | 100 | 89 [81.4-93.7] | 43 | 0.895 | - |
| drawer-open | 19.9 | 19.9 | on part | 100 | \|handle - target\| (3D) (3 cm) | yes | 38.6 mm | 100 | 78 [68.9-85.0] | 44 | 0.725 | 7.4 (0.99) |
| coffee-button | 19.9 x 9.4 | 20.9 | on part | 100 | \|button_y - target_y\| (2 cm) | yes | - | 100 | 74 [64.6-81.6] | 23 | - | 10.2 (0.85) |
| window-close | 14.1 | 14.1 | on part | 100 | \|handle - target\| (3D) (5 cm) | yes | 3.0 mm | 100 | 71 [61.5-79.0] | 71 | 0.713 | 10.6 (1.0) |
| door-unlock | 19.9 x 4.7 | 19.9 | on part | 100 | \|lock_x - target_x\| (2 cm) | yes | - | 100 | 69 [59.4-77.2] | 51 | - | - |
| button-press | 19.9 x 4.7 | 19.9 | on part | 100 | \|button_y - target_y\| (2 cm) | no: beyond | - | 100 | 67 [57.3-75.4] | 52 | - | 7.1 (0.93) |
| stick-push | 5.0 x 4.0 x 4.9 | 4.9 | independent | 100 | \|container - target\| <= 0.12 and stick grasped+lifted (12 cm) | - | - | 100 | 65 [55.3-73.6] | 0 | 0.625 | 3.7 (0.7) |
| button-press-topdown-wall | 19.9 x 9.4 | 20.9 | on part | 100 | \|button_z - target_z\| (2.4 cm) | no: beyond | - | 100 | 56 [46.2-65.3] | 13 | - | 7.1 (0.71) |
| door-open | 9.9 x 9.4 | 12.4 | on part | 100 | \|handle_x - target_x\| (x only) (8 cm) | no: interior | - | 97 | 35 [26.4-44.7] | 0 | 0.395 | 4.5 (0.95) |
| plate-slide | 19.9 x 4.9 | 20.0 | independent | 100 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 34 [25.5-43.7] | 34 | - | 7.1 (1.0) |
| reach-wall | 9.9 x 4.9 x 10.0 x 4.9 x 24.7 | 25.6 | independent | 100 | \|hand - target\| (3D) (5 cm) | - | - | 100 | 31 [22.8-40.6] | 7 | - | 8.4 (0.85) |
| window-open | 19.9 x 18.8 | 24.9 | on part | 100 | \|handle - target\| (3D) (5 cm) | yes | - | 100 | 31 [22.8-40.6] | 26 | - | 6.0 (0.76) |
| box-close | 10.0 x 4.9 x 19.9 x 7.4 | 20.5 | independent | 100 | \|lid - target\| (3D) (8 cm) | - | - | 93 | 29 [21.0-38.5] | 2 | - | - |
| button-press-topdown | 19.9 x 9.4 | 20.9 | on part | 100 | \|button_z - target_z\| (2.4 cm) | no: beyond | - | 100 | 28 [20.1-37.5] | 3 | - | 5.9 (0.99) |
| coffee-push | 19.9 x 8.9 x 9.8 x 5.0 | 10.4 | independent | 100 | \|mug - target\| (3D) (7 cm) | - | - | 100 | 25 [17.5-34.3] | 18 | - | 2.7 (0.78) |
| sweep-into | 19.7 x 10.0 | 0.0 | fixed | 100 | \|puck - target\| (3D) (5 cm) | - | - | 84 | 21 [14.2-30.0] | 3 | - | 2.7 (0.89) |
| lever-pull | 19.9 x 9.4 | 20.9 | on part | 100 | \|lever angle - desired\| (pi/24 rad) | no: outside range | - | 100 | 18 [11.7-26.7] | 0 | - | 3.5 (0.86) |
| push-wall | 9.9 x 4.9 x 10.0 x 4.9 x 1.0 | 10.1 | independent | 100 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 17 [10.9-25.5] | 2 | - | 4.3 (0.92) |
| bin-picking | 17.9 x 9.9 | 0.0 | fixed | 100 | \|cube - target\| (3D) (5 cm) | - | - | 100 | 15 [9.3-23.3] | 14 | - | 3.5 (0.98) |
| coffee-pull | 10.0 x 4.8 x 19.9 x 9.2 | 20.9 | independent | 100 | \|mug - target\| (3D) (7 cm) | - | - | 100 | 15 [9.3-23.3] | 13 | - | 2.5 (0.87) |
| handle-pull | 19.9 x 9.4 | 20.9 | on part | 100 | \|handle_z - target_z\| (5 cm) | yes | - | 100 | 14 [8.5-22.1] | 14 | - | 3.3 (0.88) |
| soccer | 19.7 x 9.4 x 19.9 x 9.9 | 21.3 | independent | 100 | \|ball - target\| (3D) (7 cm) | - | - | 93 | 14 [8.5-22.1] | 13 | - | 8.6 (0.88) |
| door-lock | 19.9 x 4.7 | 19.9 | on part | 100 | \|lock_z - target_z\| (2 cm) | yes | - | 100 | 13 [7.8-21.0] | 13 | - | - |
| pick-out-of-hole | 19.9 x 9.9 x 14.8 | 23.8 | independent | 1 | \|obj - target\| (3D) (7 cm) | - | - | 100 | 13 [7.8-21.0] | 2 | - | 5.4 (0.96) |
| pick-place-wall | 9.9 x 4.9 x 10.0 x 4.9 x 24.7 | 25.6 | independent | 100 | \|obj - target\| (3D) (7 cm) | - | - | 100 | 10 [5.5-17.4] | 2 | - | 5.4 (0.96) |
| stick-pull | 9.9 x 9.9 x 10.0 x 9.9 | 12.2 | independent | 100 | \|handle - target\| <= 0.12 and stick inserted (12 cm) | - | - | 94 | 10 [5.5-17.4] | 3 | - | - |
| disassemble | 9.9 x 14.9 x 19.4 x 14.5 | 17.0 | independent | 100 | wrench z > target z (-) | - | - | 93 | 9 [4.8-16.2] | 8 | - | 4.6 (0.96) |
| assembly | 19.9 x 9.9 | 20.1 | independent | 100 | peg aligned and hooked on the wrench (composite) (-) | - | - | 100 | 8 [4.1-15.0] | 8 | - | 2.3 (0.98) |
| hammer | 19.9 x 9.4 | 0.0 | fixed | 100 | nail joint > 0.09 m (-) | - | - | 100 | 8 [4.1-15.0] | 8 | - | 2.6 (0.94) |
| dial-turn | 19.9 x 9.4 | 20.9 | on part | 100 | \|dial point - target\| (3D) (7 cm) | n/a | - | 100 | 6 [2.8-12.5] | 6 | - | - |
| push-back | 19.6 x 5.0 x 19.8 x 9.6 | 20.9 | independent | 100 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 6 [2.8-12.5] | 6 | - | - |
| push | 19.7 x 9.4 x 19.9 x 9.9 x 1.0 | 21.3 | independent | 100 | \|puck - target\| (3D) (5 cm) | - | - | 100 | 5 [2.2-11.2] | 1 | - | 5.2 (0.97) |
| peg-insert-side | 19.9 x 19.8 x 10.0 x 29.6 | 30.0 | independent | 100 | \|peg head - target\| (3D) (7 cm) | - | - | 100 | 3 [1.0-8.5] | 2 | - | - |
| reach | 19.7 x 9.4 x 19.9 x 9.9 x 24.7 | 27.0 | independent | 100 | \|hand - target\| (3D) (5 cm) | - | - | 100 | 2 [0.6-7.0] | 2 | - | - |
| sweep | 19.9 x 9.4 | 9.4 | independent | 100 | \|puck - target\| (3D) (5 cm) | - | - | 100 | 2 [0.6-7.0] | 2 | - | - |
| hand-insert | 19.4 x 10.0 x 8.0 x 7.9 | 10.6 | independent | 100 | \|obj - target\| (3D) (5 cm) | - | - | 100 | 1 [0.2-5.4] | 1 | - | - |
| pick-place | 19.7 x 9.4 x 19.9 x 9.9 x 24.7 | 27.0 | independent | 100 | \|obj - target\| (3D) (7 cm) | - | - | 100 | 1 [0.2-5.4] | 1 | - | - |
| basketball | 19.9 x 9.9 x 19.9 x 4.9 | 20.0 | independent | 100 | \|ball - target\| (3D) (8 cm) | - | - | 98 | 0 [0.0-3.7] | 0 | - | - |
| handle-pull-side | 9.9 x 9.4 | 12.4 | on part | 100 | scaled \|handle - target\| (8 cm) | yes | - | 100 | 0 [0.0-3.7] | 0 | - | - |
| peg-unplug-side | 9.9 x 18.8 | 19.8 | on part | 100 | \|peg - target\| (3D) (7 cm) | - | - | 97 | 0 [0.0-3.7] | 0 | - | - |
| shelf-place | 19.9 x 9.9 x 19.9 x 9.9 | 20.1 | independent | 100 | \|obj - target\| (3D) (7 cm) | - | - | 91 | 0 [0.0-3.7] | 0 | - | - |

Notes:
- Shelf Place's recording failed (source hit 0), so its 0/100 replay is guaranteed.
- 29 of 50 experts never change their command when the observed goal shifts by 3 cm (`out/goal_use.csv`). These are mostly articulated tasks, whose target is attached to the part.
- Totals: replay 932/5,000 succeed at step 500 against 1,868 at any step; live 3,195 against 4,935.

## 5. What I couldn't check

- **Upstream identity.** I compared against the installed metaworld 3.1.2 package, not against the GitHub commit `b9839f6` that the article links. I made no network comparison.
- **Coverage of the re-runs.** I re-ran 480 of the 10,000 breadth episodes (12 tasks × 20 layouts × live and replay), 200 follow-up episodes, 978 grid points, 1,100 stop-measurement replays and 300 Stick Push/Hammer episodes. All re-runs matched. The remaining episodes rest on the arrays' internal consistency.
- **Follow-up recordings.** I re-recorded and fully replayed only 2 of the 10 follow-up tasks. The other 8 rely on the breadth-review's first-layout check.
- **Other platforms.** Everything ran on this Windows machine with MuJoCo 3.3.0. I did not test Linux or other MuJoCo versions; soft-limit overruns (m7) may vary with solver settings.
- **Force transfer.** The Stick Push and Hammer analyses are contact order and timing only. I did not measure force transfer.
- **Partial kinematics.** The joint-zone sweep is kinematic, with velocities zeroed. Lever Pull and Dial Turn were only partly characterized.
- **Learned policies.** Not evaluated; the claims in scope don't require them.
- **Films.** Checked on 10 sampled frames only. Captions and overlays were not checked frame by frame.

## 6. Recommended experiments

1. **An optimized open-loop baseline per task.** Fit one 500-step tape, or a waypoint sequence via CEM, on training layouts and score it on held-out layouts. This measures open-loop solvability, the right yardstick for "does the task need feedback" (M5). Compare it with the live expert and published policies.
2. **Report end-of-episode success and minimum hold time next to any-step success for every task.** The plate tasks and Door Open flip under a final-state rule (§4, *Replay at 500*).
3. **A goal-coverage diagnostic per task.** Compute the circumradius of the goal range against the tolerance, and the fraction of goals a straight sweep covers. Flag tasks where randomization is no larger than the tolerance (Plate Slide Side, the Stick Push target).
4. **A joint-limit audit of articulated tasks.**
   - Check that success is reachable within the declared limits; it isn't for the button tasks or Lever Pull.
   - Measure soft-limit overrun under the expert.
   - Report whether success requires resting at the end of travel or passing through.
5. **De-correlated sampling.** Use task-specific MT1 seeds and several recordings per task placed at random. Report task- and recording-clustered intervals.
6. **A preregistered confirmatory replication** of the high-replay set on new seeds. Exclude tasks whose recordings are identical.
7. **Stick Push.** Widen the randomization of the container start. Test the proposed tool-before-target contact diagnostic on learned policies. Add a force-transfer check (container acceleration while in tool contact).
8. **Door Open.** Report the final-angle distribution against the reward's 91°–120° band and the flag's 79°–104° band. Evaluate an angle-based success test (for example, at least 80° held).

## Appendix: commands and outputs

All commands were run from `audit/metaworld-breadth/scripts` with `../../../.venv/Scripts/python.exe -B <script>`. Every script reads the original project files read-only and writes only to `audit/metaworld-breadth/out/` (or `per_task.csv`).

| Script | What it does | Output |
|---|---|---|
| `layouts.py` | Rebuilds MT1 8711/8701/8702 for all 50 tasks; checks fingerprints and reset-seed ignorance | `out/layouts.csv` (5,050 rows) |
| `spans.py` | Per-task spans and physical-scene counts | `out/spans.csv` |
| `recount.py` | Headline counts from NPZ bits; Wilson intervals; clustered bootstrap; follow-up | `out/recount.csv` |
| `plates_check.py` | Plate experts across 100 layouts; recordings 8711–8715; 50,000-cell projection | `out/plates_check.csv` |
| `joint_targets.py` | Checker-defined success zone over each part's joint range | `out/joint_targets.csv`, `.log` |
| `stops.py` | Joint excursions during the saved replays (all 100 layouts) | `out/stops.csv` |
| `capture.py` | Capture-radius rule; recording position in the box | `out/capture.csv` |
| `grid_scan.py`, `grid_summary.py` | Tape replay over full-box grids | `out/grid_scan.csv`, `out/grid_summary.csv` |
| `stick_hammer.py` | Stick Push and Hammer bypass and control with six contact definitions | `out/stick_hammer.csv` |
| `determinism.py` | Bit-for-bit re-runs, source tapes, follow-up recount | `out/determinism.csv`, `out/followup_recount.csv` |
| `goal_use.py` | Expert sensitivity to a 3 cm goal shift | `out/goal_use.csv` |
| `build_table.py`, `table_md.py` | Per-task table | `per_task.csv`, `out/per_task_table.md` |

Film frames were extracted with `ffmpeg … -vf select='not(mod(n,90))'` to `out/frames/`.
