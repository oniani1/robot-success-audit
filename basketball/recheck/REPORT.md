# Basketball headline audit

Reviewer scope: the Basketball claims in `robot-study/article.md` (opening through "What did someone else's robot do?", plus the final-step paragraph at line 129), `robot-study/methods.md` ("Learning", "Matched first passes", "Archived data"), the launch text in `robot-study/publishing.md`, and the code and data in `basketball-check/`, `learning/`, `learn-review/`, `holdout-check/`, `robot-study/` and `traces/`.

Everything below was recomputed by my own code in `audit/basketball/scripts/`. I did not reuse the study's analysis code, except that `instrument_check.py` runs an unmodified copy of `basketball-check/audit.py` (`scripts/authors_audit.py`, same SHA-256) to test that the instrumentation does not change the dynamics. Outputs are in `audit/basketball/out/`.

## 1. Verdict

I tried to break the Basketball numbers and could not. I re-simulated all 2,900 rollouts the claims rest on with unmodified `env.step()`: 400 pilot, 1,500 clocked learned and 1,000 no-clock learned. I reconstructed every 2.5 ms physics tick on a shadow `MjData`, and its end state matched the live state bit for bit at every step. The rollouts reproduce the authors' episode tables field for field. The one exception is the pilot table's returns, which carry float32 accumulation error (m7). My own passage detector is built from the compiled rim geometry, not from the authors' thresholds, and it agrees with the authors' through/clean labels on all 2,900 episodes. The demonstrations regenerate bit-identically. Three retrained fits are bit-identical to the shipped weights. The ml-jku archive claim holds, and it is robust to one-sample-per-step sampling. So the core factual claim stands: Meta-World 3.1.2 Basketball's success predicate rewards holding the ball above and beside the rim exactly as much as putting it through, and the shaped reward prefers holding.

The problems are interpretive:
- **Critical (launch text only).** The suggested launch post says the five controllers were "trained to dunk". They were trained to copy an expert whose 50 demonstrations contain zero baskets.
- **Major.** The learning experiment is presented as the "real test" that removes the pilot's catch. By design it equalises success: both demonstration sets are identical through first success. It cannot tell us how a typical Meta-World learner behaves.
- **Minor.** Statistical framing, one fit's very different clean rate, and some wording and precision.

## 2. Findings ranked by severity

### Critical

**C1. The launch post says the robots were trained to dunk. They were trained to copy a non-dunking expert.**
- *As written* (`robot-study/publishing.md:13–17`): "We trained five robots to dunk a basketball. / 500 attempts. 475 passes. Zero baskets. / Then we changed the demonstrations. The robots made 475 baskets and earned just one extra pass." The cover alt text (`publishing.md:23`) repeats "95% success. Zero baskets."
- *What I found.* The five "A" controllers were fit by behaviour cloning (MSE on actions) to `learning/script-data.npz`: 50 rollouts of Meta-World's scripted expert. **None of those 50 demonstrations contains a basket.** "Zero baskets" is therefore what the five were taught to do, not a failure to learn a dunk that the benchmark then hid. The article body itself is accurate ("We trained five small neural networks to imitate each version", `article.md:65`). The launch line reverses the causal story, and it is the most-read sentence of the package. "Robots" also hides that these are simulated MLP controllers. "The robots made 475 baskets" refers to five *different* controllers trained on altered demonstrations.
- *Evidence.*
  - `scripts/demos_check.py` regenerates both demonstration sets from MT1 seed 42. They match the shipped arrays bit for bit (`out/demos_check.json`: `x_identical`/`a_identical` true for script and center).
  - The article's own observation-rate rule (`learning/basket_event.py`, re-typed in `scripts/extra.py`) finds 0/50 baskets in `script-data.npz`, 50/50 in `center-data.npz` and 0/50 in `minari-data.npz`. Only 1 of the 50 script demos has any downward crossing of the 249 mm plane, and it is not a basket.
- *Suggested fix.* For example: "We trained five simulated controllers to copy Meta-World's own Basketball expert. 475 of 500 attempts passed. None put the ball through the hoop. Five more, trained on the same demonstrations with a drop added after the pass, made 475 baskets and passed once more." Drop "to dunk".

### Major

**M1. The learning experiment cannot test what the article implies. Equal success is built in by design.**
- *As written:*
  - `article.md:55–57`: "There's a catch. We waited until the robot had already passed before changing its actions. Of course the score stayed the same. To make this a real test, we needed to teach the robots different endings and send them back to the start."
  - `article.md:61`: "Every observation and command matched through the first pass."
  - `article.md:69`: "One extra pass. 475 more trips through the hoop."
  - `methods.md:12`.
- *What I found.* The catch is still there, one step removed.
  - The two demonstration sets are bit-identical through first success: 4,624 shared actions; first success at steps 81–110, median 91.5. Every *first* success in the training data happens inside the shared prefix.
  - A learner that imitates well must therefore reproduce the same pass and differ only afterwards. Success rates can differ only through imitation error in the shared part, or through B's drop earning credit on its own (see the next point). The measured difference is +0.2 percentage points (pp). By fit it is +2, −1, −3, +1 and +2 pp.
  - At first success, 414 of B's 476 passes had the ball squeezed by both pads, i.e. the shared hold behaviour. The other 62 B passes were earned by the released ball falling through the zone: all 62 have no bilateral pad force and a downward speed above 0.3 m/s at first success. In 61 of them the ball crossed the rim 6–9 steps later; the 62nd (fit 0, 9018/22) fell through the zone and missed the hoop by 100 mm. That nuance is not in the article.
  - What B learns is simple: 69.5% of B's training targets (17,376 of 25,000) are the constant `[0, 0, 0, −1]` (open and stay still).
  - The learner is bespoke and not representative of how Meta-World policies are usually trained. Inputs are 9 hand-made features: hand−ball ×10, ball−goal ×5, gripper opening, hand height ×5 and a clock t/100. The model is a 2×128 MLP with single-step MSE. Typical pipelines use the 39-D state (SAC/PPO, MT-SAC) or images and point clouds (Diffusion Policy, DP3), and do not feed elapsed time.
  - The no-clock ablation removes the obvious confound: passage is 0 vs 437. But B's numbers move substantially. Passage falls from 95% to 87.4%. Fit 3 drops to 68 passes. Clean falls from 344 to 279. First passage comes 6–405 steps after success, against 6–100 with the clock.
  - The experiment does not show what a reward- or success-optimising learner does. The article concedes this at line 83.
- *Why it matters.* The article and `STUDY.md` ("Lead with the paired learning experiment") present this as the central evidence. What it actually adds over the scripted pilot is twofold:
  1. Imitation noise does not break the equality.
  2. A learned controller that dunks gets no score advantage, and one that copies the official expert loses nothing.

  These are legitimate demonstrations, but they are near-tautological given the design, and they say nothing about how often real Meta-World policies hold rather than dunk.
- *Suggested fix.* State plainly that the demonstrations share every step up to the pass, so equal pass rates were expected. Present the experiment as showing that the score is indifferent to the ending for learned controllers too, not as an independent test. Make the stronger and simpler point explicit: the official expert's own demonstrations contain zero baskets, so any imitation pipeline built on them inherits holding. Mention that 62 of B's passes came from the falling ball itself. Keep the clock-free result, but give its lower passage (87.4%) and fit-3 numbers.

### Minor

**m1. The article gives no uncertainty, and "One extra pass" invites a comparison that is noise.**
- *As written:* `article.md:69` ("One extra pass"); figure `02c-learned.png` ("One extra pass. 475 more baskets.").
- *What I found.* The experimental units are 5 training seeds per arm, paired by seed (identical initial weights and minibatch indices; confirmed by bit-identical retraining), crossed with 100 shared layouts. The 500 episodes per arm are not independent: 92 layouts have a basket on all five B fits, and 93 layouts pass on all five A fits.

  | Contrast (B − A), with clock | Mean | Fit-level 95% CI | Crossed bootstrap 95% CI |
  |---|---|---|---|
  | Any-step success | +0.2 pp | −2.5 to +2.9 | −2.4 to +3.0 |
  | Basket | +95.0 pp | 93.5 to 96.5 | 90.6 to 98.6 |
  | Success at the final step | −71.4 pp | −87.9 to −54.9 | |

  - The fit-level 90% CI for the success difference (−1.9 to +2.3 pp) supports *equivalence within ±5 pp*. That is the claim the article actually needs.
  - No-clock: success +1.0 pp (95% CI −1.8 to +3.8); basket +87.4 pp (95% CI 73.9 to 100.9).
  - A sign test on 5 fits cannot go below p = 0.0625 even for a perfect effect, so say "5 of 5 fits", not "significant".
- *Fix.* Replace "One extra pass" with "the same pass rate (95.0% vs 95.2%; per-fit differences −3 to +2 points)". Report per-fit rates or the fit-level intervals in methods. (`scripts/extra.py`, `out/extra.json`)

**m2. The tie subset conditions on an outcome and adds no evidence beyond the 469.**
- *As written:*
  - `article.md:15`: "We found 83 pairs that passed on exactly the same step. In all 83, the ball went through for B. In all 83, A held on."
  - `article.md:79`: "The broader comparison was even more consistent."
- *What I found.* The numbers are right: 83 ties over 53 layouts; ties per fit 16/6/26/15/20; 65 clean. But the first-success step is itself an outcome of each policy, so "same step" is a post-treatment conditioning. Since B went through in all 469 jointly credited pairs, "all 83" follows automatically and is not a second confirmation. "Even more consistent" is inaccurate: both are 100%. The selection is disclosed at `article.md:79` and `methods.md:14`, but only after the lede uses it.
- *Fix.* Say in the lede that the 83 are a subset of the 469 pairs, chosen afterwards for side-by-side viewing. Change "even more consistent" to "larger and just as consistent".

**m3. The pooled "344 clean" hides one fit that rarely went through cleanly.**
- *As written* (`article.md:73`): "In 108 passages the simulated ball overlapped the rim slightly. Under a stricter definition requiring a centred, contact-free descent, 344 still counted."
- *What I found.*
  - Both numbers reproduce exactly. My geometric sphere-to-capsule clearance finds 108 overlaps; they are exactly the 108 passages with MuJoCo rim contacts, with penetration up to 4.0 mm and a median of 1.1 mm.
  - **83 of the 108 overlaps come from fit 3.** By fit, clean passages are 84, 92, 75, **9** and 84 (fit-level SD 34 pp, 95% CI 27–100%). Through-passages are stable at 95/95/93/96/96.
  - "Clean" is therefore not a stable property of the B demonstrations.
  - The 23 passages that are neither clean nor overlapping are contact-free and overlap-free, but drift more than 4 mm off axis. A purely physical contact-free criterion gives 367.
- *Fix.* Add "(one of the five B controllers accounts for 83 of the 108; its clean count was 9)". Optionally give 367 as the contact-free count.

**m4. "12 millimetres above the rim" means above the rim's *centreline*.**
- *As written* (`article.md:11`): "At step 168, the centre of B's ball is 12 millimetres above the rim."
- *What I found.* The value is +12.12 mm relative to the capsule centreline at 249 mm, so the centre is at 261.1 mm. The rim tube's top is at 259 mm, so the ball's lower ~28 mm is already inside the ring. Readers will picture the whole ball above the hoop.
- *Fix.* Say "above the rim's centreline".

**m5. The archive result is partly produced by ranking on return, and the selection-free numbers are stronger.**
- *As written:* `article.md:89–93`; `methods.md:16`: "This is selection on return."
- *What I found.* The claim reproduces: 0 downward crossings anywhere in the top 1,000 at 250, 249 or 259 mm. It is not fragile to the cutoff: 0 anywhere in the top 1,500, and 0 within 80 mm of the axis in the top 2,000.

  But ranking by return mechanically works against crossings, because a basket ends the 10-per-step reward stream. The 43 episodes that cross within 80 mm have a median return of 948, against a top-1,000 cutoff of 1,503. The article never says why ranking on return matters. The selection-free statement is the stronger evidence: only 43 of 10,000 episodes (43 of the 4,089 that ever reached reward 10) show a downward crossing within 80 mm of the hoop axis.

  The v2 data also differ from v3 in ways worth one clause:
  - the ball starts at (0, 0.6, 0.0299) in all 10,000 episodes;
  - every episode has a different hoop position;
  - episodes are 200 steps long.
- *Fix.* Add the whole-archive rate and one sentence on why ranking on return favours holding.

**m6. Reset seeds are ignored in 3.1.2. Layouts come only from `task.rand_vec`.**
- *As written:* `basketball-check/README.md:9` ("reset with seed + task index"); `learning/evaluate.py:23`; `basketball-check/audit.py:110`.
- *What I found.* `SawyerXYZEnv.reset(seed=…)` documents the seed as ignored, and `set_task` freezes the rand vec. I confirmed that resetting the same task with seeds 1, 99,999 and None gives identical observations (`out/layouts.json`). This is harmless, and the README's "seed + task index" wording is cosmetic. `learn-review` already notes the overlapping seed integers.
- *Fix.* Say "layouts are MT1 tasks 0–49 of seeds 9017/9018; the reset seed has no effect in 3.1.2".

**m7. Small precision errors in `basketball-check/README.md`.**
- *As written:* "Each crossing step ended with success 0 and reward 0.055–0.091" (line 20) and "Returns were 4,222.04 and 743.38" (line 26).
- *What I found.*
  - The crossing-reward maximum is 0.0902 in both my replay and the authors' CSV, so the range is 0.055–0.090.
  - The pilot CSV totals were accumulated in float32. 396 of 400 match a float32 running sum exactly, and they differ from float64 sums by up to 0.009. The centered example's float64 return is 743.3857, i.e. 743.39.
  - The learning tables use float64 and match exactly.
- *Fix.* Recompute with `float(r)`.

**m8. The proposed observation-rate check was validated only on easy, well-separated cases.**
- *As written* (`article.md:183`): "It agreed with our higher-frequency physics labels on 2,500 attempts from 25 controllers."
- *What I found.* Confirmed: the `exit10` rule agrees with my tick-level detector on all 2,500. But every positive crossed within 5.8 mm of the axis, and every negative crossing was at least 77 mm away (`out/labels_*.csv`, `nearest_cross_mm`). The 10 mm threshold, rim bounces and pushes through the rim were never exercised. The article does caveat "bouncing shots and unfamiliar policies".
- *Fix.* Mention the margin, or add adversarial near-miss tests (§5).

**m9. "Every credited run held the ball" is true only for the main arm.**
- *As written* (`article.md:71`).
- *What I found.* True for the clocked A arm even at 2.5 ms resolution: 0 of 475 credited runs had any tick from first success to the end without positive normal force on both pads. It is not true for the no-clock A arm (3 credited runs with tick-level gaps) or the Minari arm (3). None of those had a basket.
- *Fix.* None needed in the article. Do not reuse the sentence for the no-clock models.

## 3. Claims verified as correct

All values come from my own stock-stepping replays (`scripts/sim.py`) and my own detector (`scripts/detector.py`), unless the "Method" column says otherwise.

| # | Claim | My value | Method / file |
|---|---|---|---|
| 1 | Success predicate is `sqrt(dx²+dy²+4(z−0.300)²) ≤ 0.08` (reward 10 for `<`) | 0 mismatches in 20,000 synthetic probes of the installed `compute_reward`; on axis success at z = 0.2600, not at 0.2599 | `geometry.py`, `out/geometry.json` |
| 1 | Lowest qualifying centre height 260 mm; rim centreline 249 mm; 11 mm gap | 260 / 249 / 11 mm. Capsule centres at hooplink z − 1 mm; axes within ±0.013 mm of 249 mm | same |
| 1 | Ball radius 30 mm; eight 10 mm capsules | Sphere r = 0.030 m (0.1 kg). 8 capsules r = 0.010, half-length 0.016, centres at 44–45 mm radius. On-axis clearance 4.0 mm; zero-overlap offset limit 4.0 mm. Success target = hooplink xy, z forced to 0.3 | same. Metaworld writes the site's local position to a global value, but MuJoCo's same-frame site optimisation keeps the target at the hooplink (checked) |
| 1 | "Dunk" operationalised as passage | Robust to thresholds. A 44 mm capsule-ring criterion with an exact 40.02 mm "fully above/below" bracket gives labels identical to the authors' 34/41 mm rule. Every B passage crossed within 5.2 mm of the axis | `detector.py` |
| 2 | Pilot: expert 99/100, 0 through; four endings 99/99/99/99 success, through 0/0/84/99, clean 0/0/0/99 | Identical on all 400 episodes. README table reproduced: reward-10 steps 38,439/500/2,528/1,463; fully held 38,436/500/393/869; median longest held run 403; first-hit heights 61.34–79.97 mm; offsets 51.67–76.14 mm; 3 expert crossings at ≥116 mm; release overlap ≤2.67 mm, offsets 0.67–5.78 mm; centred drops cross 76 steps after first success | `compare.py pilot`, `pilot_details.py` |
| 3 | 475 vs 476 passes; 0 vs 475 through; 344 clean; 108 rim overlap | 475/476; 0/475; 344 (4 mm clean); 108 (= MuJoCo rim contacts) | `compare.py clock` |
| 3 | 469 joint pairs (6 only-A, 7 only-B, 18 neither); A > B reward on B's crossing step in 469, 465 at 10 | Exact. The four non-10 cases: A 2.71/6.99/2.66/2.64 vs B 0.08–0.10 | `recount.py`, `out/recount.json` |
| 3 | A more total reward in all 469; opening 4,271.67 vs 765.87 | 469/469 (minimum margin 1,235); 4,271.67 / 765.87 | same |
| 3 | 83 ties, 53 layouts, crossing 62–86 steps after first credit (median 77); 65 clean; both pads at first and A = 10 on B's crossing step in all 83; first tie is (0, 9017, 12) | All exact; `heights.csv` matches my replay to the stored precision | `extra.py`, `recount.py` |
| 3 | Opening example: both pass at 93 (cumulative 202 vs 204, matching the video poster); B +12.12 mm at 168, −6.01 mm at 169; crossing tick 843, inside step 169; rewards 0.0794 vs 10; both squeezing at 93 (A 218.7/222.8 N, B 245.8/251.8 N) | Exact | `recount.py` |
| 3 | No-clock 0/500 vs 437/500 | 0 / 437 (clean 279). Evaluation table and holdout ticks and contact masks match exactly | `compare.py noclock` |
| 3 | Final-step success 357 vs 0 | 357 / 0 (no-clock 271 / 3) | `compare.py clock` |
| 3 | 81.5% of training actions changed | 20,376 / 25,000 = 81.504%; every suffix action differs | `recount.py` |
| 3 | Every credited A run had both pads pressing at every sampled step from first success to the end | Yes, at 12.5 ms observations and at 2.5 ms ticks (0 of 475 runs with a gap) | `compare.py clock` |
| 4 | Independent detector vs authors' labels | Agreement on all 2,900 episodes for through, and for the 4 mm clean label. Geometric contact-free clean = 367 | `detector.py`, `out/labels_*.csv` |
| 5 | Stock stepping reproduces the instrumented results | All 1,500 clocked and 1,000 no-clock rows of `evaluation.csv` match exactly (first, success, end, tens, total with sequential float64 summation, final_z, first/last_held, layout). The `learn-review` per-step cache (positions, rewards, flags, pad forces) matches exactly | `compare.py` |
| 5 | Instrumentation does not alter dynamics | Fits 0 and 3 × script/center × seed 9017 × 50 layouts: qpos at every step, ball observations, rewards and all 2,501 tick positions are bit-identical between the authors' `instrument()` and stock `env.step()`. The authors' `passage()` gives the same labels on their ticks and mine. By code, gymnasium's `_step_mujoco_simulation` is `ctrl` + `mj_step(nstep=5)` + `mj_rnePostConstraint`; the hook does the same 5 `mj_step` calls plus read-only sampling (`mj_contactForce` only reads), and is installed after `reset()` | `instrument_check.py`, `out/instrument_check.json` |
| 6 | Train and test layouts do not overlap; 100 test layouts are distinct | 0 exact overlaps. Nearest training layout 7.84 mm in (ball xy, hoop xy); median 30.1 mm, the same as a same-distribution draw (31.3 mm), so the test layouts are new in-distribution draws. All 100 ball xy and all 100 hoop xy are unique; minimum pairwise 12.9 mm | `layouts.py` |
| 6 | Weights come from `train.py` with matched seeds and no model selection | Retrained script-0, center-0 and no-clock center-3 in `pokecube/.venv` (torch 2.7.1+cpu, NumPy 1.26.4): **all six tensors bit-identical** to the shipped npz. Demonstrations regenerate bit-identically | `retrain.py`, `demos_check.py` |
| 7 | Archive top 1,000 of 10,000 by return: zero downward crossings | 0 at 250, 249 and 259 mm. SHA-256 matches the pin. obs[4:7] is the ball: reward-10 recomputation from 4:7 matches all 2,000,000 samples (the hand slot fails); start z = 0.0299 m; slots 7:11 are unit quaternions; frame-stack slots 22:25 equal the previous 4:7. Segmentation: `dones` every 200; continuity within episodes; all 9,999 boundaries are resets. Sampling: after first reaching reward 10, no top-1,000 ball came within 9.9 mm of the plane (median minimum 40 mm), and none ended below it, so a missed crossing would need a sub-12.5 ms down-and-up excursion | `traces_check.py`, `out/traces_check.json` |
| — | Minari arm (README): 471 / 1 / 0 / 377 | Exact | `compare.py clock` |
| — | Clean passages all came from released balls | B: no robot contact from fully-above to fully-below in any of the 475 passages | `detector.py` (`assisted_before`) |

Context, not an error: the A controllers hold the ball about 66 mm above the rim centreline and about 43 mm off axis toward the backboard. The ball touches the backboard or its connector in a median 16% of post-success ticks. "Holding above the rim" is accurate, but it is more precisely "pinned against the backboard above the back of the ring".

## 4. What I could not check

- **External citations** (the PR 248 discussion, TemporalOT, the Schmied et al. collection protocol, Hugging Face dataset cards). Not fetched; outside this scope and covered by the prior-art reviewer. I verified the archive's bytes against the pinned hash and its internal consistency, not who produced it or how.
- **The source environment of the ml-jku v2 data.** Its fixed ball start suggests a non-MT1 v2 configuration. I can only describe the data.
- **The full video** `01-basketball.mp4`. I checked the poster frame's numbers (202 / 204 at step 93) and the `tie.csv` data the renderer uses. `tie.csv` rewards match the replay to about 3e-9 (8-digit rounding), and positions match exactly. I did not check every frame or the "slowed down" editing.
- **Retraining all 25 fits.** I retrained 3, all bit-identical. The holdout review's weight-initialisation reconstruction is consistent with this.
- **Physical realism.** MuJoCo soft contacts allow up to 4 mm of rim penetration in B's passages. Whether a rigid ball would rattle in or bounce out in those 108 cases is unknown.
- **Prevalence in published Basketball policies.** Outside this experiment. The article explicitly disclaims it.

## 5. Additional experiments I recommend

1. **Reward and success optimisation on v3.** Train SAC or PPO (≥5 seeds, about 2–5M steps) on default Basketball, keep stepping past success, and score baskets with the tick detector. This is the experiment the article says is open. The return gap (A beats B by ≥1,235 in every pair) predicts holding.
2. **Standard imitation pipelines.** Rerun the A/B comparison with the full 39-D observation, no clock, and a standard policy class (a diffusion policy or an action-chunking transformer), with ≥10 training seeds. Pre-register an equivalence margin for success (e.g. ±5 pp) and analyse with fit and layout as crossed random effects.
3. **Public checkpoints.** Roll out published Basketball policies (e.g. LeRobot MT50 / SmolVLA, DP3-style pipelines trained on scripted demos) with continued stepping. That would estimate how common holding is in the literature.
4. **A pure dunk arm.** Script a dunk that centres at +108 mm without first resting in the zone, and measure how often the falling ball alone is credited. The 62 B passes earned this way (61 of them baskets) suggest a centred drop is reliably credited, which would make the "can't tell" point symmetric.
5. **Adversarial tests for `exit10`.** Lateral offsets of 4–40 mm on the release script, rim bounces, gripper-assisted pushes through the ring, and balls passing just outside the ring. Report false positives and negatives near the 10 mm threshold.
6. **Reporting.** Publish per-fit tables and fit-level intervals in methods, and state the reward asymmetry (about 10 per step held versus about 0.05–0.1 per step after a basket) as a second, stronger misalignment than the success flag.

## Reproduction

From `audit/basketball/scripts` with the project interpreter (`..\..\..\.venv\Scripts\python.exe -B`):

- `sim.py clock|noclock|pilot|clock-minari`: stock replays with tick reconstruction. Uses 4 workers; about 3 minutes per 1,000 episodes.
- `compare.py clock|noclock|pilot`, then `extra.py` and `pilot_details.py`: comparisons, detector labels and statistics.
- `geometry.py`, `layouts.py`, `recount.py`, `traces_check.py`, `instrument_check.py`, `demos_check.py`.
- `retrain.py "<root>\learning" script 0` (add `--no-clock` for the no-clock fits), run with `..\..\..\pokecube\.venv\Scripts\python.exe`.

The per-tick replay cache is `audit/basketball/out/cache/`, 2,900 episodes, about 420 MB. I left it so the lead can rerun `compare.py` and `extra.py` without re-simulating. It is fully regenerable with `sim.py` (bit-identical to the authors' caches) and can be deleted. All other outputs in `out/` are small JSON and CSV files.
