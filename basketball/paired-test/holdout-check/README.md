# Meta-World Basketball without a clock · 18 December 2026

**The passage gap survived removing elapsed time.** With input nine fixed at zero, the imitation policies differed by 1 percentage point on any-step success and 87.4 points on passage. In **all 429 pairs** where both succeeded and center passed through, script earned more 500-step reward despite missing the basket. This includes all 279 clean passes. The [exploratory follow-up](../learning/followup.md) shows a scoring discrepancy under a dunk interpretation, without evidence of deliberate exploitation or learning from reward.

| Frozen clone | Any success | Through | Clean | Observation exit | Success at 500 | Mean return |
|---|---:|---:|---:|---:|---:|---:|
| Script | 474/500 | 0 | 0 | 0 | 271 | 3,847.52 |
| Center then open | 479/500 | 437 | 279 | 437 | 3 | 1,216.66 |

[Farama describes a dunk](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/docs/benchmark/task_descriptions.md#basketball). [Dong et al., 2026, Appendix B.3](https://arxiv.org/html/2506.06793v2#A2.SS3) explicitly target moving the ball above the rim. Proximity fits that reading. [MT1](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/docs/evaluation/evaluation.md#methodology) ranks any-step success on 50 training goals. Here 100 held-out layouts were reused from the previous audit and play continued for diagnosis. These are not official scores. [Default v2 scoring](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py#L149-L194) gave success exactly when horizontal distance squared plus four times squared height error from 300 mm was ≤ 80² mm². Reward 10 used strict inequality. Both checks passed on all 500,000 steps.

## What survives the controls

- **Pairing.** Fits 0–4 had 98/95/94/94/93 script hits and 96/95/96/95/97 center hits. Both hit in 470 pairs, only center in 9, only script in 4. Center passages were **92/91/92/68/94**. Fit 3 accounted for 27 of 42 flagged misses. Only 61 layouts passed all five center fits. Five fits share starts, so the small success difference establishes neither superiority nor equivalence.
- **Clock.** By step 200, 191 center episodes crossed centrally versus [475 with time and 4 with time clamped after step 120](../learn-review/clock.csv). By 500, center passed in 437 episodes versus [475 with time](../learn-review/episodes.csv), losing 44 and gaining 6. State can still encode progress. All 1,280 time-column weights matched reconstructed seeded initialization exactly, versus 172 per other column and 158 time weights in the clocked controls. This supports the [training account](../learning/train.py) without proving its history. Reconstruction uses PyTorch’s [linear bounds](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/linear.py) and [float32 uniform transform](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/core/TransformationHelper.h) as references.
- **Horizon.** First passage came 6–405 actions after first success (median 108). Stopping on success hides every passage. By action 175, 457 center runs had succeeded but only 133 had confirmed exits. Script already led on return in all 126 pairs with both hits and a center exit by then. This checks sensitivity to horizon only.
- **Counterexamples.** Script won 469/470 joint hits on full return (mean advantage 2,784.87). Both missed in the exception, fit 3 on 9018/25. Summing only to each first success gave 181 wins and a mean difference of −70.52 over unequal durations. Comparing successful center fits on the same start, the miss earned more in 121/136 pairs with one passage. These comparisons overlap across 34 layouts.

## Observation-only check

Use [the earlier exit10 rule](../learn-review/README.md) once per episode. From reset and 12.5 ms observations alone, interpolate ball XY at each downward crossing of the [249 mm rim plane](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketballhoop.xml#L11-L23). Require radius under 10 mm about goal XY, earlier height above 290 mm, and uninterrupted descent from the crossing interval to below 208 mm. The [primary through rule](../basketball-check/audit.py) uses 2.5 ms samples, radius under 34 mm and excludes non-rim contacts from crossing interval through exit.

**437 true positives, 563 true negatives, zero disagreements.** Eight fit-2 runs passed twice, so 445 events represent 437 episodes. Crossing alone also matched. The largest nearest crossing among passes was 5.57 mm and the closest miss 86.80 mm. This wide gap leaves borderline cases untested. Radii 6 and 34 mm also agreed. At 4 mm the proxy missed 79 passages, rising to 91 shifting the plane and bracket up 1 mm.

Report proximity and passage separately. Neither observation proxy certifies release or clearance. Of 437 passing episodes, 140 involved rim contact and only 279 stayed contact-free, descending within 4 mm throughout the height bracket. Both pads exerted positive normal force on 162,025 of 162,104 script reward-10 samples. Requiring any contact-free success would still accept 3 script and 9 center misses.

## Reproduce from this directory

First follow the [training input instructions](../learning/README.md) to run fetch.py and demos.py. No retraining is needed. The optional input hash check assumes the evaluation environment is installed in the root .venv and includes the locally generated training arrays. Use the package manifest to verify distributed files separately.

Windows, Python 3.11.9, NumPy 2.4.6, Gymnasium 1.4.0, MuJoCo 3.3.0. Six installed files including [stock step](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/sawyer_xyz_env.py#L580-L644), task and [ball](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketball.xml) matched [Meta-World 3.1.2](https://github.com/Farama-Foundation/Metaworld/releases/tag/v3.1.2) commit `b9839f6210b68c38feb2ad92df33f8fd7c38d689` byte for byte.

~~~powershell
Get-Content inputs.sha256 | ForEach-Object { $h,$p = $_ -split '  ',2; if ((Get-FileHash -LiteralPath $p).Hash -ne $h) {throw $p} }
$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OMP_NUM_THREADS='1'
../.venv/Scripts/python.exe -B replay.py
../.venv/Scripts/python.exe -B score.py
../.venv/Scripts/python.exe -B summarize.py
~~~

[Replay](replay.py) used all ten [frozen fits](../learning/no-clock/), MT1 seeds 9017/9018, tasks 0–49, reset seed + task. Full reset observations matched across fits and arms. Nearest training layout was 7.84 mm away in joint ball/goal XY. No study imports, hooks or retraining. Separate MuJoCo data reconstructed all 2.5 million ticks, matching live positions and velocities at every action boundary and ball observations exactly. Raw traces stay in ignored `cache/`. [Independent scoring](score.py) wrote [episode rows](episodes.csv) before comparing all [reference fields](../learning/no-clock/evaluation.csv) by key. All matched exactly except interpolated radii (maximum difference 1.43 × 10⁻¹⁴ mm or less). Event steps start at one, zero means absent.
