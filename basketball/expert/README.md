# Meta-World basketball-v3 · 18 December 2026

**The official scripted expert reached success on 99/100 tasks while holding the ball, with zero baskets.** Its median longest run of consecutive, fully held reward-10 steps was **403** out of 500. An action-only control dropped the ball cleanly through **99/100** hoops. On all 99 matched pairs, continuing the expert earned a higher undiscounted return.

The [task description](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/docs/benchmark/task_descriptions.md#L41-L42) says “Dunk the basketball into the basket.” The [MT1 metric](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/docs/evaluation/evaluation.md#L9-L23) counts any success. The [evaluation helper](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/evaluation.py#L48-L82) enables [termination on success](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/wrappers.py#L217-L231). **It would stop before the branches diverge.** Repeated rewards and later baskets are diagnostics from the [raw environment](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/sawyer_xyz_env.py#L595-L640).

## Paired replay

Independent replay matched all 18 fields in all 300 [pilot](../basketball.py) rows exactly. Each condition used the same 50 MT1 train tasks per seed (42, 2026), reset with seed + task index (zero-based). Each followed the [official expert](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/policies/sawyer_basketball_v3_policy.py#L25-L62) through first success. Task 2026/27 never triggered the switch.

| Continuation | Ever / final success | Reward-10 steps | Fully held 10s | Through | Clean |
|---|---:|---:|---:|---:|---:|
| Expert | 99 / 94 | 38,439 | 38,436 | 0 | 0 |
| Retreat closed | 99 / 0 | 500 | 500 | 0 | 0 |
| Open immediately | 99 / 1 | 2,528 | 393 | 84 | 0 |
| Center then open | 99 / 0 | 1,463 | 869 | 99 | 99 |

- All 99 first hits had bilateral pad force throughout the step. Ball centers were 61.34–79.97 mm above the rim midplane and 51.67–76.14 mm off axis. The expert had only three downward plane crossings anywhere, all ≥116 mm off axis. All three reward-10 steps lacking bilateral force were in 42/30.
- The pilot’s 80 mm test agreed on all 84 immediate-release passages (0.67–5.78 mm off axis). Each involved rim contact during descent (up to 2.67 mm simulated overlap). In [2026/35 at step 500](rim.png), one pad of the open gripper pressed on the ball (0.60 N) alongside rim contact (1.44 N). It earned 404 tens without crossing.
- The centered control uses `12 × (observed goal + [0,0,.108] − ball)` and grip +0.6 for 60 steps after first success, then zero translation and grip −1. Actions clipped to [−1,1], no state edits. All 99 clean drops crossed 76 steps after first success. Each crossing step ended with success 0 and reward 0.055–0.091.

## One paired example · seed 42, task 0

![MuJoCo views of the expert holding the ball and the centered drop clearing the hoop](frames.png)

[Side-by-side GIF](replay.gif) uses selected steps with pauses and hidden site markers. [Expert](script.csv) steps 97–500 gave 404 straight held tens. [Centered drop](center.csv) ticks 848–872 went from +42.28 to −43.76 mm with no ball contacts. The plane crossing between ticks 861 and 862 was 0.298 mm off axis, inside step 173. Returns were 4,222.04 and 743.38.

## What was measured

[Default v2 reward and flag](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py#L73-L94) use [scaled distance](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py#L147-L194) `sqrt(dx² + dy² + 4(z−0.300)²)` in meters. Success requires ≤0.080 and 10 requires <0.080. Even on axis, success requires z ≥0.260 m. At the physical midplane z = 0.249 m the minimum distance is 0.102 m. Passage and release are absent from the predicate.

[Audit](audit.py) splits each five-tick call into five [Euler steps](https://github.com/google-deepmind/mujoco/blob/3.3.0/src/engine/engine_forward.c#L1121-L1139), reading pre-integration geometry and [normal forces](https://github.com/google-deepmind/mujoco/blob/3.3.0/include/mujoco/mujoco.h#L507-L508) together, plus the final forwarded state. Across 1 million 2.5 ms ticks, fully held means positive ball force at both pads for all five ticks plus the endpoint. Endpoint positions and bilateral labels matched observations and [touching_object](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/sawyer_xyz_env.py#L401-L440).

**Through** requires prior height >+41 mm, a downward interpolated center crossing within 34 mm of axis, then strictly descending to below −41 mm with only rim contacts permitted from the crossing bracket through exit. **Clean** additionally requires strictly descending without any ball contact and staying within 4 mm of axis across the entire bracketed slab. The [30 mm sphere](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketball.xml#L5) and [eight 10 mm rim capsules](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketballhoop.xml#L11-L22) need 40 mm separation from capsule axes. Compiled axes lie ≥44 mm radially out and <1 mm vertically from the plane. Worst clean offset was 3.016 mm, leaving ≥0.98 mm clearance even along linear tick segments.

Limits include two fixed task sets, force as a grasp proxy, soft contacts and linear interpolation. The above-rim objective appears in [Fu et al., NeurIPS 2024, §4.3](https://papers.nips.cc/paper_files/paper/2024/file/dcd297696d0bb304ba426b3c5a679c37-Paper-Conference.pdf#page=7). The evidence concerns metric validity. No claims about novelty, intent or trained policies.

## Reproduce from the workspace root

```powershell
Set-Location .\basketball-check
..\.venv\Scripts\python.exe -B audit.py
..\.venv\Scripts\python.exe -B render.py
```

Windows, Python 3.11.9, [Meta-World 3.1.2](https://pypi.org/project/metaworld/3.1.2/), MuJoCo 3.3.0, Gymnasium 1.4.0, NumPy 2.4.6, packaging 26.4, Pillow 13.0.0. Installed task, policy, ball/hoop XML, base environment, evaluator and wrappers matched [v3.1.2](https://github.com/Farama-Foundation/Metaworld/tree/b9839f6210b68c38feb2ad92df33f8fd7c38d689) byte for byte. Task, policy and ball/hoop XML also matched [Dec 8 upstream](https://github.com/Farama-Foundation/Metaworld/tree/f64d245e75fdb4387a70bcf4ae520e8ec2afca93).

[Episodes](episodes.csv) preserves pilot fields in meters relative to hooplink (z = 0.250 m), followed by audit fields in ticks or mm relative to the capsule midplane. [Release](release.csv), [retreat](retreat.csv) and the two example logs use tick 0 at reset, rewards only every fifth tick. [Render replay](render.py) checks stock batched stepping against both example traces at every control endpoint.
