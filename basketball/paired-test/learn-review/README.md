# Learned Meta-World Basketball | Independent replay, 18 December 2026

**The success flag barely separates these policies. The ball trajectories do.** In 469 paired runs where both v3 clones reached success, the script clone earned more cumulative reward in every pair. The centered clone passed the ball through in all 469, the script clone in none. These are behavior-cloned controllers. This demonstrates a scoring discrepancy under a dunk interpretation, without evidence of deliberate exploitation or learning by reward optimization.

| Frozen clone, 500 runs each | Ever successful | Both pads at first success | Successful at 500 | Through | Clean | Mean 500-step return |
|---|---:|---:|---:|---:|---:|---:|
| v3 script | 475 | 475 | 357 | 0 | 0 | 3,834.56 |
| v3 center then open | 476 | 414 | 0 | 475 | 344 | 711.34 |
| Minari v2 to v3 | 471 | 469 | 377 | 1 | 0 | 3,869.70 |

## What the benchmark measures

Farama describes a [dunk](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/docs/benchmark/task_descriptions.md#basketball). [TemporalOT §4.3](https://papers.nips.cc/paper_files/paper/2024/file/dcd297696d0bb304ba426b3c5a679c37-Paper-Conference.pdf#page=7) explicitly describes reaching above the rim. That interpretation makes proximity a reasonable target. The [MT1 protocol](https://metaworld.farama.org/evaluation/evaluation/) scores any successful step on the 50 training goals. Here the score uses that flag on **100 new MT1 starts**, with continued stepping for diagnosis. These aren't official benchmark scores.

The [3.1.2 environment, default v2 reward](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py) uses horizontal ball-to-goal distance squared plus four times squared height error from 300 mm. Success requires the sum ≤ 80² in mm², reward 10 uses strict inequality. All 750,000 steps agreed with both tests. Success requires center height ≥260 mm, at least 11 mm above the rim plane. All 167,326 script steps at 10 had positive normal force on both pads. This is a contact proxy at observation times, with no claim of a continuous grasp.

## Pairing and timing

- Matched by fit, MT1 seed and task, with identical full reset observations across policies. Both flagged in 469 pairs, only center in 7, only script in 6, neither in 18. Center minus script success differences by fit 0–4 were +2, −1, −3, +1, +2 percentage points. The pooled +0.2 points establishes no reliable advantage or equivalence. Passage differences were +95, +95, +93, +96, +96. Center passed on all five fits for 92/100 starts, on none for four. Only five fits share these starts. Avoid independent-episode error bars.
- Across the 469 joint hits, script averaged **+3,295.24** return over 500 steps and won 467/469 at discount 0.99. Summing only to each policy's first success reversed the mean difference to **−52.05** and script won just 188. Those prefixes have unequal duration. Neither return is the MT1 ranking rule.
- All 475 center passages crossed **6–100 steps after** first success (median 75). At the first returned sample below the plane, zero were flagged and median reward was 0.071. Stopping on success hides every passage. At step 150, cumulative successes were 468 script and 417 center, with just three confirmed center exits. Final-step scoring also favors holding.
- **Clock stress test** ([paired rows](clock.csv)). Keeping the center networks' elapsed-time feature at min(t,120)/100, with zero-based t and identical ball positions through action 121, reduced downward crossings within 10 mm by step 200 from 475 to **4** (0, 2, 1, 0, 1 by fit). Any successes fell from 476 to 418. The clock matters in this intervention. Frozen time creates unusual inputs and the window ends at 200, so this cannot establish failure forever or what a separately trained clock-free model would do.

## Geometry and a practical fix

Use the [collision rim](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketballhoop.xml) at z = 249 mm. Its eight capsules have radius 10 mm and nearest axes about 44 mm from center. A 34 mm opening radius for a point leaves only about **4 mm** of guaranteed centered clearance for the [30 mm radius ball](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketball.xml).

The study's through test brackets a downward crossing inside 34 mm by samples above +41 and below −41 mm. It requires descent without non-rim contact from the crossing interval through exit. It permits rim contact and earlier assistance. Clean requires uninterrupted descent, no contacts and radial offset under 4 mm throughout that bracket.

- Of 475 center passages, 367 descended contact-free across the bracket. Computing sphere clearance against each finite capsule axis found negative gaps at one or more physics samples in 108 (worst overlap 4.00 mm), versus just 30 at the interpolated plane. Clean counts by fit were 84, 92, 75, **9**, 84. A 95% through rate does not imply 95% unobstructed baskets.
- The lone Minari passage (fit 4, 9018/36) had 2.44 mm maximum overlap and was assisted before crossing. Center 0, 9018/22 got success but missed by 100 mm. Even requiring some contact-free success would accept that miss and two Minari misses.
- **Report proximity and passage separately.** At ordinary 12.5 ms steps, interpolate XY between successive ball centers straddling 249 mm downward. Count a candidate within 10 mm of hoop XY (`cross10`). For `exit10`, require an earlier height above 290 mm and continued descent from the crossing interval to below 208 mm. Latch the event once. Both matched through on all 1,500 rows. Crossing counts also held at 6 or 34 mm and at the 250 mm site plane for 10 mm. At 4 mm the center count changes from 428 to 410 with that plane shift. Requiring a monotone 10 mm corridor throughout (`clear10`) rejects 32 study passages.
- These are retrospective proxies. Sampling can miss reversals, and interpolation cannot certify release or rigid clearance. Test on other policies before standardizing. For a dunk objective, continue past proximity, log contacts separately and reward confirmed exit once. Preserve legacy scores for comparison. Avoid assuming passage always entails a flag in future analyses.

## Data checks and reproduction

The [design](../learning/design.md) was locally recorded after scripted exploration. All 50 v3 pairs succeeded at steps 81–110. Only 4,624/25,000 actions formed the identical prefix through success. **81.5% of targets changed**, including 60 centering steps per demo then opening. The fitted policies also differ on shared prefix observations (median largest action-coordinate difference 0.054–0.058 by fit). The [training code](../learning/train.py) supports matched initialization and minibatch draws by seed. Final weights alone cannot verify training history or model selection.

The [pinned Minari archive](https://huggingface.co/datasets/farama-minari/metaworld/blob/1c174f9e3390f7e92861a1856f5b19e5d7b2fcb7/basketball/expert-v0/data/main_data.hdf5) matched the pre-action observations and clipped targets exactly. All 50 reached 10. All 50 layouts matched v3 in order within 1.2e−16 m, with 15,963 identical clipped action vectors and 23 identical whole action sequences. Treat this as version transfer. The nearest evaluation layout was 7.84 mm away in joint ball/goal XY space. Reset seed integers overlap across the two batches, but all 100 physical layouts are distinct.

From this directory, using the supplied Python 3.11.9, NumPy 2.4.6, Gymnasium 1.4.0, MuJoCo 3.3.0, h5py 3.16.0 and [Meta-World 3.1.2](https://github.com/Farama-Foundation/Metaworld/releases/tag/v3.1.2) on CPU with up to three workers, run in order.

~~~powershell
../.venv/Scripts/python.exe -B replay.py
../.venv/Scripts/python.exe -B inputs.py
../.venv/Scripts/python.exe -B geometry.py
../.venv/Scripts/python.exe -B analyze.py
../.venv/Scripts/python.exe -B timing.py
~~~

[Input hashes](inputs.sha256) record the inputs at the time of the original review. The follow-up added an optional time ablation to the training and evaluation scripts. For current files see the archive manifest. Obtain the three training arrays and the public archive with the [learning commands](../learning/README.md) before running inputs.py. The installed task, [step implementation](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/sawyer_xyz_env.py#L580), [expert](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/policies/sawyer_basketball_v3_policy.py) and both XML files matched the linked commit byte for byte. No study imports, training, hooks or changes to env.step. Raw observations and diagnostics stay in ignored cache/. [Episode checks](episodes.csv) matched every [reference row](../learning/evaluation.csv) exactly except for allowing 1e−9 mm tolerance on interpolated radii. Event steps are one-based, zero means absent.

For [485 observed descents](descents.csv), a separate MuJoCo data object reconstructed 2.5 ms ticks around the event, matching untouched positions and velocities at every replayed interval boundary. An initial fixed window was too short for Minari. The final check follows the height bracket. This verifies observed events and counts against the CSV, without exhaustively searching between all other control samples.
