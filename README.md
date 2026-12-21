# What robot success rates actually count: evidence archive

<p align="center"><img src="article/media/00-cover.png" alt="100% success. Zero dunks. A released robot policy holds a basketball above the hoop of Meta-World's Basketball task, re-rendered from the simulator state." width="100%"></p>

The evidence behind the article "100% on the dunk test, zero dunks: what robot success rates actually count" ([full text](article/article.md)). Every number we measured comes from a script and a table here. Numbers quoted from papers are cited in the article.

Published robot policies score 100% on Meta-World's Basketball, a task that says "Dunk the basketball into the basket", without ever putting the ball through the hoop. We ran them past the moment they were scored, then read the success checks of seven more widely used benchmarks. In five, the check or the scoring rule doesn't match the task as described. ACT and LIBERO largely held up.

## In motion

<table>
<tr>
<td width="50%"><a href="article/media/01-tdmpc2.mp4"><img src="assets/tdmpc2.gif" alt="A released TD-MPC2 checkpoint holds the ball inside the credited zone above the hoop's ring; the success flag is on from step 48 to the end, and the ball never goes through."></a></td>
<td width="50%"><a href="article/media/04-pair.mp4"><img src="assets/pair.gif" alt="Our two controllers on the same start: A holds the ball above the rim; B lets go and the ball drops through the hoop at step 169. Both are credited."></a></td>
</tr>
<tr>
<td valign="top"><sub><b>Scored a success. Never dunks.</b> A released TD-MPC2 checkpoint, real time, no cuts. The violet zone is what the success check credits. <a href="article/media/01-tdmpc2.mp4">MP4</a> · <a href="article/media/raw/01-tdmpc2-mujoco-raw.mp4">raw MuJoCo footage</a></sub></td>
<td valign="top"><sub><b>Same score, different robot.</b> A copies the benchmark's expert; B learned the same demonstrations with an edited ending. Both are credited; only B dunks. Half speed. <a href="article/media/04-pair.mp4">MP4</a> · <a href="article/media/raw/04-pair-mujoco-raw.mp4">raw MuJoCo footage</a></sub></td>
</tr>
</table>

<p align="center"><img src="assets/scoreboard.gif" alt="Animated bar chart: four robots are credited 95 to 100% on Basketball and put the ball through the hoop 0% of the time; only our edited control does both." width="85%"></p>

## What we found

<table>
<tr>
<td width="50%"><a href="basketball"><img src="article/media/02-where.png" alt="Side and top views of the credited zone above the rim and where 400 published-policy episodes left the ball."></a></td>
<td width="50%"><a href="basketball/paired-test"><img src="assets/rules-reward.gif" alt="Animated timeline of controllers A and B: credit tracks and cumulative reward; the any-step rule credits both, the final-step rule fails the one that dunks."></a></td>
</tr>
<tr>
<td valign="top"><sub><b>Credit ends above the rim.</b> The zone's lowest point is 260 mm; the rim is at 249 mm. <a href="basketball">basketball/</a></sub></td>
<td valign="top"><sub><b>Neither scoring rule checks for a dunk</b>, and the reward pays to hold. <a href="basketball/paired-test">basketball/paired-test/</a></sub></td>
</tr>
<tr>
<td><a href="article/src/archive_data.py"><img src="assets/archive.gif" alt="Animated histogram of returns in a public training archive; the 42 episodes that put the ball through all rank below the top-1,000 cutoff."></a></td>
<td><a href="maniskill"><img src="assets/maniskill.gif" alt="ManiSkill's published PPO checkpoints, credited at some step against credited at the end: Push Cube, Pull Cube and Roll Ball fall to 0%."></a></td>
</tr>
<tr>
<td valign="top"><sub><b>Rank by reward and the dunks disappear:</b> 42 of 4,089 zone-reaching episodes dunk, none in the top 1,000. <a href="article/src/archive_data.py">archive_data.py</a></sub></td>
<td valign="top"><sub><b>ManiSkill 3: credited on the way past, gone by the end.</b> <a href="maniskill">maniskill/</a></sub></td>
</tr>
<tr>
<td><a href="simplerenv-libero/simplerenv"><img src="article/media/08-simpler.png" alt="SimplerEnv's success code and a scripted robot that never lets go, credited in 93 of 96 episodes."></a></td>
<td><a href="metaworld-other/discover"><img src="assets/limits.gif" alt="Meta-World Lever Pull and Button Press: expert success falls from 97-100% to 0% when one joint limit is stiffened."></a></td>
</tr>
<tr>
<td valign="top"><sub><b>SimplerEnv: the robot never has to let go</b> (93 of 96). <a href="simplerenv-libero/simplerenv">simplerenv-libero/simplerenv/</a></sub></td>
<td valign="top"><sub><b>Meta-World: success that exists only because joints are soft.</b> <a href="metaworld-other/discover">metaworld-other/discover/</a></sub></td>
</tr>
<tr>
<td><a href="gymnasium-robotics"><img src="article/media/10-hand.png" alt="Shadow Hand: the same block pose scored a failure turned the short way and a success turned the long way."></a></td>
<td><a href="gymnasium-robotics"><img src="article/media/11-kitchen.png" alt="FrankaKitchen: the credited span of each subtask's joint; the sliding cabinet counts from 7 of 44 cm."></a></td>
</tr>
<tr>
<td valign="top"><sub><b>Shadow Hand: same pose, opposite verdicts</b> (17–44% of Block and Egg episodes). <a href="gymnasium-robotics">gymnasium-robotics/</a></sub></td>
<td valign="top"><sub><b>FrankaKitchen: "slide open the cabinet" counts at 7 cm.</b> <a href="gymnasium-robotics">gymnasium-robotics/</a></sub></td>
</tr>
<tr>
<td><a href="metaworld-other"><img src="article/media/12-plate.png" alt="Plate Slide Side: 50 scored targets inside a cabinet that never moves."></a></td>
<td><a href="act"><img src="article/media/13-act.png" alt="ACT: 123 of 126 credited handoffs and 101 of 104 credited insertions are real."></a></td>
</tr>
<tr>
<td valign="top"><sub><b>Plate Slide Side: the goal moves, the cabinet doesn't.</b> <a href="metaworld-other">metaworld-other/</a></sub></td>
<td valign="top"><sub><b>ACT held up: early, but mostly not wrong.</b> <a href="act">act/</a></sub></td>
</tr>
</table>

<p align="center"><img src="article/media/14-questions.png" alt="Four questions for any robot success rate: any step or final step; does evaluation stop at the first success; what does the check measure, in code; what does the robot do next." width="70%"></p>

Also in the article: robomimic's ToolHang credits a wrench 5% onto its hook, and Square's release test passes while the handle is gripped ([robomimic/](robomimic)); LIBERO's goal checks held up, and its bowl credits are early but real ([libero/](libero), [simplerenv-libero/](simplerenv-libero)).

## Where each claim lives

| Article section | Folder | Start with |
|---|---|---|
| Basketball, published policies: TD-MPC2 and Sample Factory, 400 episodes with deterministic actions, plus sampled-action runs | `basketball/published-policies` | `REPORT.md`, `results.csv`, `runs/` |
| Basketball, the built-in scripted expert: 99/100 credited, 0 baskets | `basketball/expert` | `README.md`, `episodes.csv` |
| Basketball, the paired test: A copies the expert, B has an edited ending; 475 vs 476 credited, 0 vs 475 baskets; 437 without the clock input | `basketball/paired-test` | `learning/README.md`, `learning/summary.csv`, `holdout-check/` |
| Basketball, independent re-check: all 2,900 rollouts re-simulated, zone and rim geometry (260 and 249 mm) | `basketball/recheck` | `REPORT.md` |
| Basketball, the public training archive: 42 of 4,089 zone-reaching episodes put the ball through, median return 988 | `article/src/archive_data.py`, `article/data/archive_returns.csv` | |
| ManiSkill 3: success once vs success at end, Roll Ball demos, Lift Peg Upright | `maniskill` | `REPORT.md` |
| SimplerEnv: credit with the object still in the gripper, 93/96 | `simplerenv-libero/simplerenv` | `NOTES.md`, `hover_episodes.csv`, `counterfactual.csv` |
| robomimic and robosuite: ToolHang at 5%, Square's release test | `robomimic` | `REPORT.md` |
| Meta-World joint limits (Lever Pull, Button Press) and Dial Turn | `metaworld-other/discover` | `REPORT.md` |
| Meta-World Plate Slide Side | `metaworld-other` | `repro_plate_goal.py`, `breadth/REPORT.md` |
| Shadow Hand quaternion sign; FrankaKitchen's 0.3 tolerance | `gymnasium-robotics` | `REPORT.md` |
| ACT Transfer Cube | `act/transfer` | `REPORT.md` |
| ACT Insertion: the on-table gap, pin contact flicker | `act/insertion` | `REPORT.md` |
| LIBERO goal checks and stored initial states | `simplerenv-libero` | `REPORT.md` |
| LIBERO bowls: early credit, 96/100 settle | `libero/bowls` | `README.md` |
| Figures, clips and chart data | `article/src`, `article/data`, `article/media` | `data.py`, `figures2.py` |

## Layout and paths

The scripts were written in one working tree and are copied here by study. Their paths use two placeholders: `<project>` for that tree's root and `<data>` for a large-data folder (downloads, run outputs, renders). The original folders map to this archive as follows:

| Original | Here |
|---|---|
| `audit/published-policies` (run outputs from `<data>/runs`) | `basketball/published-policies` (`runs/`) |
| `basketball-check` | `basketball/expert` |
| `learning`, `holdout-check`, `learn-review` | `basketball/paired-test/…` |
| `audit/basketball` | `basketball/recheck` |
| `audit/discover/<area>` | `maniskill`, `simplerenv-libero`, `robomimic`, `gymnasium-robotics`, `metaworld-other/discover`, `act/insertion` |
| `audit/metaworld-breadth` | `metaworld-other/breadth` |
| `audit/act-transfer` | `act/transfer` |
| `libero-study`, `libero-check` | `libero/bowls`, `libero/check` |
| `x-article-v2/{data,media,src}` | `article/…` |

To run a script as written, restore the original folder names or adjust its paths.

## Versions and inputs not included

- **Meta-World** 3.1.2 (b9839f6) on MuJoCo 3.3.0.
- **TD-MPC2:** checkpoints `metaworld/mw-basketball-{1,2,3}.pt` from Hugging Face `nicklashansen/tdmpc2` @8fb2a82. They were run on a rebuild of the v2 scene they were trained on (`basketball/published-policies/v2shim.py`).
- **Sample Factory:** Hugging Face `qgallouedec/basketball-v2` @294a607.
- **Public training archive:** Hugging Face `ml-jku/meta-world` @80192a4, file `2M/basketball-v2.npz`, sha256 `2cdabaee538b47b0ee661d08d92cda0b47e660b2f55bcd5f7b293e078de3f7b6`.
- **ManiSkill** 3.0.1 on CPU physics, with the project's published PPO checkpoints and official demonstrations.
- **SimplerEnv** @eddb569 with ManiSkill2_real2sim @ef7a4d4, on the Linux build.
- **robosuite** 1.4.1 (c848ca8), **robomimic** 0.3.0 and MuJoCo 2.3.7, with robomimic's proficient-human datasets and model-zoo BC-RNN checkpoints.
- **Gymnasium-Robotics** 1.4.2, with the Minari D4RL kitchen datasets.
- **LeRobot ACT:** `lerobot/act_aloha_sim_transfer_cube_human` (9e93545) and `lerobot/act_aloha_sim_insertion_human` (33259aa), run in gym-aloha.
- **LIBERO**, under MuJoCo 2.3.7 and 3.2.7.

Not included:
- Checkpoints, datasets and benchmark assets: fetch them from their sources at the pins above.
- The per-step arrays of the published-policy runs. The run scripts regenerate them.
- The per-tick state cache that `basketball/recheck/scripts/recount.py` reads. The re-check scripts regenerate it.

## Media

- `article/media` holds the figures and clips as published.
- `assets/` holds GIF versions of the two clips and the animated charts, for this README. GitHub doesn't play MP4 files from a repository inline, so each GIF links to its MP4.
- **Re-renders.** The two Basketball clips, the cover and the Lever Pull, Shadow Hand and Plate Slide Side stills are recorded simulator states re-rendered in Blender. Geometry and poses come from the simulator; colours, camera, the tile under each scene and the overlays are ours. The Blender toolkit isn't included.
- **Raw footage.** The original MuJoCo footage of both clips, and the raw Plate Slide Side frame, are in `article/media/raw`.
- **Rebuilding figures.** `article/src/figures2.py` rebuilds the figures. It needs the fonts Anybody and Atkinson Hyperlegible Next (both SIL Open Font License); install them first.

## How this was made

AI coding agents, including Anthropic's Claude Code, wrote most of the analysis code, ran the simulations and drafted the reports. Separate agents re-checked the results. This is internal replication, not external review.

## License

Code: MIT (`LICENSE`). Data, text, figures and clips: CC BY 4.0.
