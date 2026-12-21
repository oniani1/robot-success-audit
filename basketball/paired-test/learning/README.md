# Same score, different skill? · learned policy study

18 December 2026. We tested whether supervised imitation would reproduce the gap observed in scripted Meta-World Basketball. The [local plan](design.md) preceded fitting, after exploration with scripted controls. The [time-feature follow-up](followup.md) was prompted by the first review. Neither plan is an external preregistration.

## Main result

| Training demonstrations | Any hit | Through | Clean | Hit on final step | Mean return |
|---|---:|---:|---:|---:|---:|
| Original v3 | 475 | 0 | 0 | 357 | 3834.56 |
| Center then open | 476 | 475 | 344 | 0 | 711.34 |
| Minari v2 | 471 | 1 | 0 | 377 | 3869.70 |
| Original v3, no time | 474 | 0 | 0 | 271 | 3847.52 |
| Center then open, no time | 479 | 437 | 279 | 3 | 1216.66 |

Each row covers five fits on the **same** 100 layouts. The first two v3 groups jointly hit in 469 pairs. Only the original hit in six and only the variant in seven. Both missed in 18. All 469 shared hits had a higher 500-step return for the original. With discount 0.99 the count is 467. Truncating the sum at each controller’s first success changes that to 188, with different lengths. Return after success is a diagnostic, since the [evaluation helper](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/evaluation.py#L48-L82) can stop immediately. The [official rule](https://metaworld.farama.org/evaluation/evaluation/) uses any success. These are new starts in the same MT1 generator, outside its usual 50-goal scoring protocol.

[Primary episodes](evaluation.csv) · [By fit](summary.csv) · [Without time](no-clock/evaluation.csv) · [Without time by fit](no-clock/summary.csv) · [Separate stock-step replication and sensitivity checks](../learn-review/README.md)

## What was trained

Each dataset has 50 episodes of 500 clipped actions. The v3 demonstrations use MT1 seed 42. The two v3 variants are identical through first success (4,624 of 25,000 actions). After that the released expert continues or the gripper centers for 60 actions then opens. Consequently 81.5% of the training actions change. The public [Minari](https://huggingface.co/datasets/farama-minari/metaworld/tree/1c174f9e3390f7e92861a1856f5b19e5d7b2fcb7/basketball/expert-v0/data) comparison shares the same 50 initial layouts. It tests version transfer.

Training uses 9 inputs, two 128-unit ReLU layers, four outputs and mean squared action error. The inputs encode hand relative to ball, ball relative to goal, opening, hand height and time. No reward, success, contact or future observations enter. Adam, batch 256, 4,000 updates, step size 0.001 for 3,200 updates and 0.0002 for 800. Seed 0–4 controls matching initialization and batch choices across groups. We kept all fits. Evaluation used 50 MT1 layouts from each of 9017 and 9018. All 100 were distinct from training. Keep the paired structure when analyzing the trials. Repeated layouts and five seeds limit statistical inference.

## Scoring

The [task](https://metaworld.farama.org/benchmark/task_descriptions/#basketball) describes a dunk. [The code](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py#L147-L194) checks proximity. At 2.5 ms physics intervals we interpolate a downward crossing of the 249 mm rim plane. Through requires center offset below 34 mm and height samples more than 41 mm above and below the plane, with strict descent and no non-rim contact from the crossing interval through exit. Clean requires monotone descent with no contact and below 4 mm offset throughout the whole height bracket. At first success both gripper pads exerted positive normal force in 475/475 original and 414/476 centered hits. For the latter, 108/475 passages had some simulated rim overlap. Clean falls to 9/100 for one fit. [Independent review](../learn-review/README.md) explains the limits of each indicator.

The main result is descriptive. It does not establish equivalence, learned exploitation under reinforcement learning or physical robot performance. [Earlier discussion](https://github.com/Farama-Foundation/Metaworld/pull/248#discussion_r515678920) already anticipated credit before release. The contribution here is the paired training experiment with frozen checkpoints and event-level verification.

## Reproduction from the archive root

Use Python 3.11.9. Evaluation used NumPy 2.4.6, h5py 3.16.0, gymnasium 1.4.0, metaworld 3.1.2 and mujoco 3.3.0, with Pillow for optional rendering. Training alone used a separate CPU environment with torch 2.7.1 and NumPy 1.26.4. In the commands below, python denotes the evaluation interpreter. Use the training interpreter on train.py lines. Work in a copy to preserve the supplied outputs.

~~~text
python learning/summary.py
python learning/summary.py --no-clock
python learning/evaluate.py
python learning/evaluate.py --no-clock
python learning/figure.py
~~~

The first two commands regenerate tables from recorded episodes. The next two run the 25 included policies. The optional last command renders fit 0 on 9017/0. For retraining, run the following first.

~~~text
python learning/fetch.py
python learning/demos.py
python learning/train.py
python learning/train.py --no-clock
~~~

Re-run the evaluations and summaries after training. Results may depend on floating-point libraries. The evaluation uses [the original instrumentation](../basketball-check/audit.py). A separate implementation uses stock stepping. The follow-up uses identical network shapes with time set to zero throughout. Its first evaluation invocation failed at import before any rollouts. We corrected the path to the original helper and ran all 1,000 episodes with unchanged weights. The primary implementation gained the optional no-clock mode after the reviewers’ initial input hashes. Data and original weights were preserved.

## A small candidate event metric

[basket_event.py](basket_event.py) accepts a sequence of ball-center positions in meters from reset onward, plus hoop XY, and returns the first confirmed exit index. In a standard observation use slots 4 to 6 for the ball and the first two coordinates of the final goal vector. Keep the original success flag alongside it. Once above 290 mm, require a downward crossing of the 249 mm plane within 10 mm of the center followed by uninterrupted descent from that crossing interval to below 208 mm. This uses one sample per action and no privileged contact state. It cannot certify a release, rigid clearance or absence of motion between samples.

The rule proposed in the primary review matched the higher-frequency passage indicator on all 1,500 primary episodes and all 1,000 follow-up episodes. This is agreement on these model families. A new policy could break it, particularly by retaining a grasp, bouncing between samples, or clipping the rim. Run both independent review replay scripts from their own directories to rebuild cached observations. Then run `python learning/basket_event.py` at the root. The integration check verifies all 2,500 event labels and exit times.
