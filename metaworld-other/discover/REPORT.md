# Meta-World discovery hunt: new checker and protocol problems

**Scope.** Meta-World v3 as installed: metaworld 3.1.2 (= GitHub commit b9839f6), MuJoCo 3.3.0, Gymnasium 1.4.0, NumPy 2.4.6, Windows. The v2 era was checked at commit 04be337 (March 2023, the TD-MPC2 pin), from source plus the v2 scene XMLs compiled with MuJoCo 3.3.

**Method.**
- Every number below comes from simulation scripts in `scripts/` and `repro/`; raw rows are in `out/`.
- Layouts are `metaworld.MT1(task, seed=s).train_tasks` for s = 7 and 8 (100 layouts per task). The finish test and the dial check use seed 7 only. All episodes run 500 steps with no early termination.
- Interpreter: the project `.venv`, read-only. A separate venv (`<data>\envs\mwdiscover-plot`, matplotlib only) composes the figures.

## Ranked findings

| # | Finding | Tasks | Severity | Confidence | Novelty |
|---|---|---|---|---|---|
| F1 | Success requires turning the lever about 90° the *wrong way* through its own joint stop. Success comes only by overpowering the stop. | lever-pull | High (for what the score means) | High | **NEW** |
| F2 | The success threshold lies 3–13 mm *beyond* the button's end stop. A button pressed fully home scores as a failure. | button-press, -wall, -topdown (MT10), -topdown-wall | Medium–high | High | **NEW** (confirms an internal lead) |
| F3 | Soft-stop overdrive makes Coffee Button success transient: the scripted expert scores 0/100 at the final step. With a rigid stop it scores 100/100. | coffee-button | Medium | High | **NEW-QUANTIFICATION** |
| F4 | "Rotate a dial 180 degrees" is checked as "rotate at least 78.5°". The scripted expert turns 86–94° and stops. | dial-turn | Medium | High | **NEW** |

F1–F3 share one mechanism, and one experiment shows it (`fig4_stiff_limit_success.png`). Only the softness of the object's own joint limit is changed (`solref` 0.02 s → 0.005 s, `solimp` 0.9/0.95 → 0.99/0.999). Everything else stays as shipped. The four button tasks and Lever Pull then fall from 97–100% to **0%**. Drawer Open (success at the stop) and Coffee Button (success inside the travel) keep 100%. Halving the timestep changes nothing. The effect is deterministic, not flaky: it depends entirely on how soft the joint limit is.

---

### F1. Lever Pull: credit requires driving the lever 82–97° past its own joint stop, in the opposite direction from the one the scene allows

**Claim.** `lever-pull-v3` scores success only when the lever's hinge sits at q ∈ [−1.70, −1.44] rad. The scene declares that hinge limited to [0, +1.57] rad, so success lies entirely outside the joint's range. The scripted expert reaches it only by overpowering the soft limit, and then winds the lever on to as much as −301°.

**Evidence** (100 layouts; `out/limit_dependence_part2.csv`; `scripts/limit_dependence.py`):

| | Any-step success | Final-step success | Median of the furthest excursion past the stop |
|---|---|---|---|
| As shipped | **100/100** | **0/100** | **5.20 rad (298°)** |
| Timestep halved (1.25 ms, frame_skip 10) | 100/100 | 0/100 | 5.20 rad |
| Lever joint limit stiffened | **0/100** | 0/100 | 0.078 rad |

- **Joint.** `LeverAxis` is a hinge about x with `range="0 1.57"` (`assets/objects/assets/lever.xml:8`) and `limited="true"` from its default class (`lever_dependencies.xml:15`). The compiled model confirms `jnt_limited = 1`.
- **Predicate.** `lever_angle = -qpos`, desired π/2, success when `lever_error <= π/24` (`envs/sawyer_lever_pull_v3.py:165–168, :92`). That means q = −π/2 ± 7.5°: the lever pointing straight **up**. Positive q (the only allowed direction) turns the lever **down**. Posed at either stop, the predicate is false (kinematic sweep, `repro/repro_joint_stop.py`).
- **Expert behaviour.** First success comes at steps 64–97 (median 80), when the lever enters the band at q = −1.44 to −1.47 rad, 83–84° on the wrong side of its stop. The lever is then driven on: 79/100 layouts end with q < −4 rad (wound 230–301° over the axle), and the rest between −2.1 and 0 rad. `fig2_lever_trace.png` shows the trace for layout 0. `fig1_lever_pull.png` shows rendered frames: (b) the lever posed at its declared stop, pointing down, success 0; (c) the expert at first success; (e) a layout wound to −301°.
- **Same in v2.** The v2 asset at 04be337 has the identical joint (`assets_v2/objects/assets/lever.xml:8`). The issue therefore spans every v2 and v3 result since November 2020.

**Design-intent check.**
- The official task description is "Pull a lever down 90 degrees" (Meta-World paper task table; metaworld.farama.org/benchmark/task_descriptions). That matches the joint range.
- The code was changed to point the lever up. PR #117 (June 2020): "lever-pull-v1 is only solvable if the lever somehow phases through the table … I changed a `-=` to a `+=` … now it's consistently solvable." The class docstring repeats this (`sawyer_lever_pull_v3.py:20–28`), and the v2 reward comment says "get the lever to point straight upward" (`:163`).
- The joint range was never flipped. "Consistently solvable" therefore rests on MuJoCo letting a position-controlled hand push a hinge 1.5 rad through its limit.
- This is a real inconsistency, not intended behaviour. The documented task (down) can't be credited, and the credited task (up) is physically forbidden by the model.

**Why it matters.**
- Lever Pull is in MT50 and ML45 (train). It is reported per task in the 50-task Meta-World suites used by TD-MPC2, DP3 and Meta-World+.
- Under the final-step convention (TD-MPC2: "successful if the final step of an episode is successful"), the benchmark's own expert scores 0/100. A policy that holds the lever up would score; one that overshoots like the expert would not.
- Any port with stiffer or differently tuned limits makes the task unsolvable: a MuJoCo upgrade, MJX/Warp, another engine, or a rigid-stop sim-to-real check.
- The dense reward is built on the same out-of-range target, so RL agents are paid to break the joint limit.
- Low Lever Pull scores in papers may partly reflect this physically impossible target, not difficulty.

**Repro.** `python repro/repro_joint_stop.py 20` (about 2 minutes). It prints the range, the success band, success at the stops, and the expert as shipped vs stiffened.

**Novelty search** (log in Appendix B):
- No issue, PR, doc or paper mentions the lever joint range or limit penetration.
- PR #117 and the docstring document only the target flip.
- → **NEW.**

### F2. Button Press (×4): the success threshold sits beyond the button's end stop

**Claim.** In all four button tasks the success predicate requires the button to travel past the end of its declared slide range. The required overshoot is 13.0 mm (button-press), 9.1 mm (both topdown variants) and 3.1 mm (wall). A button pressed fully to its stop is scored as **not pressed**.

**Evidence** (100 layouts per task; `out/limit_dependence_part1.csv`, `part2.csv`):

| Task | Success needs q ≤ | Overshoot past stop needed | Expert as shipped (any / final) | Expert's median overshoot | Stiff stop |
|---|---|---|---|---|---|
| button-press-v3 | −0.0730 m | 13.0 mm | 100 / 100 | 27.0 mm | **0 / 0** |
| button-press-wall-v3 | −0.0631 m | 3.1 mm | 97 / 97 | 23.9 mm | **0 / 0** |
| button-press-topdown-v3 (MT10) | −0.0691 m | 9.1 mm | 100 / 100 | 32.3 mm | **0 / 0** |
| button-press-topdown-wall-v3 | −0.0691 m | 9.1 mm | 100 / 100 | 26.1 mm | **0 / 0** |

- **Joint.** `btnbox_joint` is a slide with `range="-0.06 0"`, `limited="true"` (`assets/objects/assets/buttonbox.xml:14`).
- **Object point.** The object is the button body + 0.193 m along the press axis (`envs/sawyer_button_press_v3.py:93`). The target is the `hole` site (`:114`). Success is `obj_to_target <= 0.02` (`:74`); the topdown thresholds are 0.024 (`…topdown_v3.py:74`) and the wall threshold is 0.03 (`…wall_v3.py:76`).
- **At the stop.** Posed at q = −0.060, button-press has obj_to_target = 33.0 mm against a 20 mm threshold: success 0 (`figures/raw/button_frames.json`, `fig3_button_press.png` panel a).
- **The dense reward pays for pushing through the stop.** `button_pressed` has its full-credit band at obj_to_target ≤ 5 mm (`:150`). That is 28–33 mm past the stop, where the expert actually sits.
- Halving the timestep leaves every number unchanged. v2 at 04be337 has the identical joint (`assets_v2/objects/assets/buttonbox.xml:14`).

**Design-intent check.**
- The renders show that at its declared stop the red cap still protrudes about 4 cm from the housing. The success zone corresponds to the cap being flush (`fig3_button_press.png`).
- So the checker and the visuals agree that "pressed" means flush; the joint range is the part that is wrong. Either way, as shipped, credit measures whether the arm can push a 10 g button 1–3 cm through a soft constraint.
- Issue #389 ("button press reward functions also reward pulling on button", 2023) and #433 (near_object flag) are about other aspects of the button reward. Neither mentions the stop.

**Why it matters.**
- button-press-topdown is one of the MT10 tasks, and the four button tasks appear in essentially every MT10/MT50/ML45 and imitation-learning (DP3, Diffusion Policy, VLA) table.
- Scores are high only because MuJoCo's default limit softness (and the strong mocap weld) lets the button go through the stop. A port with stiff limits, or any check that respects the modelled mechanism, turns these "easy" tasks into impossible ones.
- The tasks' near-100% success is therefore partly a property of the solver, not the policy. Published numbers stay internally comparable, but they don't certify "button pressed" in any physical sense.

**Repro.** `python repro/repro_joint_stop.py 20` (same script as F1).

**Novelty.** The project's breadth audit noted the thresholds as a kinematic lead (`metaworld-breadth/REPORT.md` m7, B3). Nothing public was found. This report adds the dynamic verification, the stiff-stop counterfactual (100 → 0 in all four tasks) and the visual evidence. → **NEW** (publicly).

### F3. Coffee Button: soft-stop overdrive turns a reachable success into a transient one

**Claim.**
- Coffee Button's success band (q ∈ [0.010, 0.050] m) overlaps the button's travel [0, 0.03] m, so success is reachable inside the range.
- But the scripted expert drives the 3 cm button to about 0.063 m: 33 mm past its stop, 2.1× its travel, and beyond the band. It is credited only while passing through.

**Evidence** (100 layouts):

| Condition | Any-step success | Final-step success | Overshoot |
|---|---|---|---|
| As shipped | 100 | **0** | 33.1 mm |
| Stiff stop | 100 | **100** | 0.8 mm |

- Joint: `assets/objects/assets/coffeemachine.xml:27` (`range="0 0.03"`).
- Predicate: `envs/sawyer_coffee_button_v3.py:80`.

**Why it matters.** Final-step scoring (TD-MPC2 and similar) gives the benchmark's own expert 0% here purely because of solver softness. Any-step scoring hides this.

**Novelty.** The project's breadth table already records expert final-step success = 0 (`live_end`). The mechanism and the counterfactual are new. → **NEW-QUANTIFICATION.**

### F4. Dial Turn: "rotate 180°" is scored as "rotate ≥ 78.5°", and the expert does a quarter turn

**Claim.**
- The success sphere (7 cm) is larger than the dial pointer's radius (5 cm). Any turn of 78.5° or more, in either direction, is credited.
- The scripted expert turns the dial about 90° and stops, so demonstrations and success rates for Dial Turn measure a quarter turn.

**Evidence.**
- **Geometry.** The pointer is the dial centre + 0.05·(sin θ, −cos θ, 0) (`envs/sawyer_dial_turn_v3.py:87–97`). The target is the dial base + (0, 0.03, 0.03) (`:111–112`). Success is distance ≤ 0.07 (`:16, :76`).
- **Kinematic sweep** over θ ∈ [−180°, 180°]: success holds for |θ| ∈ [78.5°, 180°], 56.6% of a full turn (`repro/repro_dial_turn.py`).
- **Expert, 50 layouts.**
  - First success comes at a median of −83.2° (−86.2 to −78.6).
  - The final angle has a median of −89.8° (−93.9 to −86.4).
  - It ends successful in 50/50.
  - In 0/50 does the dial end beyond 170°.
- **The dense reward gives no incentive to continue.** `in_place` is fully satisfied inside the same 7 cm sphere (`:141`).

**Design-intent check.**
- The task description is "Rotate a dial 180 degrees" (paper task table; docs).
- The target sits on the 180° side: the pointer at 180° is closest to it, at 36 mm, which suggests the half turn was intended.
- v1 used a 3 cm threshold. The v2 reward rewrite (PR #267, 2020, no description) raised it to 7 cm, which admits 78.5°.
- So the "180°" is either stale documentation or a too-loose threshold. In both cases the published task name and description overstate what is measured.

**Why it matters.** Dial Turn is in ML45 and MT50 and appears in many imitation and VLA tables. Those numbers certify a quarter turn.

**Novelty.** No issue or PR mentions it. Web searches for dial-turn success thresholds found nothing. → **NEW** (low–medium stakes).

---

## Checked and found sound (one line each)

- **Trivial agents on all 50 tasks × 100 layouts** (`out/trivial_agents_part1.csv`, `part2a.csv`, `part2b.csv`; 16,500 episodes).
  - Zero action, gripper-close only and gripper-open only score **0 successes in 11,500 episodes**.
  - **No episode is credited at step 1.**
  - Uniform-random actions (5,000 episodes) succeed in 100, all but 3 on articulated parts: drawer-close 29, handle-press 29, coffee-button 15, handle-press-side 13, door-lock 5, door-unlock 2, and 1 each on dial-turn, faucet-open, handle-pull-side, window-open, peg-unplug-side, push and soccer.
  - The one anomaly: in window-close the predicate is already true on the *reset observation* in 100/100 layouts. `reset_model` sets the window joint without `mj_forward`, so the first observation shows the handle 20 cm away, at the closed position. This is already reported (issue #613, PR #618, both open), so it goes in Appendix A.
- **Goal in the observation.** The `np.clip` added for #383 doesn't corrupt the goal: in all 16,500 goal-observable MT1 episodes on 50 tasks, the observed goal equals the scored `_target_pos` (max error 0.0) at reset and at step 1.
- **v2 body-order / qpos bug class** (`scripts/v2_qpos_audit.py`, `out/v2_qpos_audit.csv`): compiling every v2 XML at 04be337 shows that **only Basketball** wrote arm joints (j2–j4) from `_set_obj_xyz` (PR #476). In the other 49 v2 tasks the reset write lands on the object's own joint, or the task never calls it. No other v2 task had the Basketball frozen-start bug.
- **Drawer Open (MT10).** Success sits exactly at the stop (q = −0.160) and remains 100/100 with a stiff stop. The 43 mm overdrive is cosmetic.
- **"Finish vs hold" incentive scan** (`scripts/finish_test.py`, 20 layouts, `out/finish_test.csv`). Basketball reproduces as the control: release → final success 0/20, return 408 vs 4,132 for holding.
  - No other Basketball-like case: bin-picking, sweep, assembly and peg-insert-side keep credit when the robot lets go and leaves.
  - Shelf-place and box-close keep 100% final success either way, but the reward favours holding over releasing by 7–9% (4,161 vs 3,835; 4,090 vs 3,809): minor.
- **No-op MuJoCo writes.** The only `data.xpos` writes are the two plate tasks, already documented. **History addendum:** v2 on mujoco-py moved the Plate Slide Side cabinet correctly (`self.sim.model.body_pos[...]`). The dead `data.body("puck_goal").xpos` line was introduced in the mujoco-py → mujoco migration, PR #421 (12 July 2023). The cabinet bug therefore affects Metaworld ≥ 2.0 results, not mujoco-py v2 results.
- **Copy-paste comment** "Force target to be slightly above basketball hoop" in `sawyer_handle_pull_v3.py:130` and `…handle_pull_side_v3.py:132`: the comment is stale, and there is no `target[2] = …` line, so the code is unaffected. The same goes for "Emphasize Z error" with `scale = [1, 1, 1]` in handle-pull-side.
- **Sweep.** The description says "Sweep a puck off the table", but the target is 20 cm inside the table edge. This is intentional and documented: commit 0383c39 / PR #209 (2020) says "Goal Position is now on the table instead of off the table as the table is too big". The public description is stale (see Appendix A).

## Appendix A. Already documented, or found earlier by this project (not reported as findings)

| Item | Status |
|---|---|
| Basketball target above the rim; expert holds; reward prefers holding | Documented (PR #248, source comment, TemporalOT). Reproduced as the control here. |
| Basketball v2 body order froze the ball start | Documented (PR #476). This report confirms it is the **only** v2 task with that bug. |
| Plate Slide Side cabinet never moves | Found by this project. New detail: introduced in PR #421, absent from mujoco-py v2. |
| Expert end-of-episode success drops on many tasks (sweep-into 25%, shelf-place 31%, box-close 54%, push-back 6%, …) | In this project's breadth table (`live_end`). The finish test confirms it: stopping at first success keeps credit in 89–100% of layouts. |
| Sweep target moved onto the table | Documented in commit 0383c39 / PR #209; docs still say "off the table". |
| Window Close: the reset observation is stale (handle shown closed; predicate true on the reset obs in 100/100 layouts) | Issue #613 and PR #618 (open, Nov–Dec 2026). Reproduced here. |
| Button reward also rewards pulling | Issue #389 (2023, closed). |
| MuJoCo-version sensitivity of peg-insert-side and the stick-task thermos slide | PR #578 / #584 discussions (2026). |

## Appendix B. Novelty search log

- **GitHub (`gh search issues --repo Farama-Foundation/Metaworld --include-prs`):**
  - "lever", "lever pull", "lever-pull", "lever_pull", "LeverAxis", "lever-pull-v2", "upward" → #117, #265 (target flip and reward rewrite only).
  - "button press", "btnbox", "coffee button", "coffee-button" → #389, #433, #481 (reward and flag questions only).
  - "joint limit", "joint range", "penetrat", "soft limit", "end stop", "overshoot", "limited", "solref", "constraint", "physics", "timestep" → nothing relevant (#578 and #493 cover MuJoCo upgrades, without lever or button).
  - "dial", "dial-turn", "quarter turn", "180" → #267, #139, #185, #602 (unrelated).
  - "goal site render", "_set_pos_site" → #467 (reach only).
  - Issues read in full: #383, #389, #433, #481, #378, #324, #578, #493, #265, #117, #602.
- **Git history** (local clone, read-only): `git log -S` for the lever and sweep targets, `body("puck_goal").xpos`, and the dial threshold. Commits 0383c39, 19411bd, ffe2cd3 and PR #117 text.
- **Web:**
  - "Meta-World lever pull joint limit lever rotates wrong direction success";
  - "Meta-World button press button pushed beyond joint limit penetration success threshold";
  - "Meta-World dial turn success 90 degrees instead of 180 degrees threshold".
  - Also the Meta-World docs task-description page. Nothing relevant beyond the task descriptions.
- **Not searched:** full text of every paper that uses these tasks. The novelty status is "no mention found", not proof of absence.

## Appendix C. Reproduction, data and leftovers

| Script | Output |
|---|---|
| `repro/repro_joint_stop.py [n]` | F1–F2 (and the Drawer Open control): ranges, success bands, as shipped vs stiff stop |
| `repro/repro_dial_turn.py [n]` | F4 |
| `scripts/limit_dependence.py` | `out/limit_dependence_part1.csv` (buttons), `part2.csv` (topdown-wall, lever, drawer-open, coffee-button) |
| `scripts/trivial_agents.py` | `out/trivial_agents_part1.csv` (15 tasks × 4 policies × 100), `part2a.csv` (14 tasks) and `part2b.csv` (21 tasks), both with zero/close/random. From part 2 on, the static-hand policies use 200 steps: none of part 1's 4,500 static 500-step episodes succeeded at any step |
| `scripts/finish_test.py` | `out/finish_test.csv` (9 tasks × 20 layouts × 3 endings) |
| `scripts/v2_qpos_audit.py` (run with `-I`) | `out/v2_qpos_audit.csv` |
| `scripts/render_lever_button.py`, `render_lever_spin.py`, `make_figures.py` | `figures/` (see `figures/README.md`) |
| `scripts/goal_site_check.py` | `out/goal_site_check.txt`: **unverified lead**, see below |

**Unverified lead, not a finding.** After `step()`, several visible goal sites are not at the scored target in mjData:
- the sweep-v3 `goal` site sits at the world origin while the target is (0.5, y, 0.01);
- pick-out-of-hole is 34 cm off;
- the door-lock, faucet and other secondary markers keep their XML positions.

The likely cause: `step()` writes `data.site_xpos` (`_set_pos_site`) and then calls `mj_forward`, which recomputes it. Rendered checks and the intent of each marker were not verified in the time box. Issue #467 fixed only reach.

**Kept on D:.**
- `<data>\metaworld-discover\v2src\` holds the v2 sources extracted with `git show 04be337` (53 files, < 1 MB).
- `<data>\envs\mwdiscover-plot\` is the plotting venv (matplotlib, about 100 MB). Delete it when the figures are final.
